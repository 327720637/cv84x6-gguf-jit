#include "sharding.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace cv84x6::backend {

namespace {

bool ends_with(const std::string& s, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

bool contains_substr(const std::string& s, const char* sub) {
    return s.find(sub) != std::string::npos;
}

} // namespace

bool k_divisible_for_sub_block_row_split(ggml_type type, int64_t K, uint32_t n_ranks) {
    if (n_ranks <= 1u || K <= 0 || (K % static_cast<int64_t>(n_ranks)) != 0) return false;
    const int64_t blck = std::max<int64_t>(1, static_cast<int64_t>(ggml_blck_size(type)));
    if ((K % blck) != 0) return false;
    const int64_t k_sub = K / static_cast<int64_t>(n_ranks);
    if ((k_sub % blck) == 0 || (k_sub % 32) != 0) return false;
    // Full-block K-quants that unpack losslessly to group_size=32 DQ2 (W4-g32 for Q4_K/IQ3_S,
    // compact split-plane W5-g32/W6-g16 for Q5_K/Q6_K when k_sub % 128 == 0, else W8-g32)
    // can be sliced along K at any 32-element boundary.
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ3_S;
}

bool k_divisible_for_row_split(ggml_type type, int64_t K, uint32_t n_ranks) {
    if (n_ranks <= 1u || K <= 0) return false;
    const int64_t blck = std::max<int64_t>(1, static_cast<int64_t>(ggml_blck_size(type)));
    if ((K % blck) != 0) return false;
    if ((K % static_cast<int64_t>(n_ranks)) == 0) {
        const int64_t k_sub = K / static_cast<int64_t>(n_ranks);
        if ((k_sub % blck) == 0) {
            if (ggml_is_quantized(type)) {
                if ((k_sub % 32) != 0) return false;
                if ((type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
                     type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_XS) &&
                    (k_sub % 256) != 0) {
                    return false;
                }
            }
            return true;
        }
        if (k_divisible_for_sub_block_row_split(type, K, n_ranks)) {
            return true;
        }
    }
    // 64-aligned uneven RowSplit (e.g. K=704 -> [384,320] for TP=2 or [192,192,192,128] for TP=4;
    // K=2112 -> [1088,1024] or [576,512,512,512]) for any dense or <=64-elem block quant type
    // (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL/MXFP4/NVFP4).
    if (is_aligned_shardable(K, n_ranks, 64u) && blck <= 64 && (64 % blck) == 0) {
        return true;
    }
    return false;
}

uint32_t choose_ffn_tp_split_align(int64_t split_dim,
                                   uint32_t n_ranks,
                                   bool down_uses_sub_block_k_slice) {
    // Sub-superblock K-quant down-projections (e.g. Q4_K/Q5_K/Q6_K/IQ3_S where
    // K/n_ranks is 32-aligned but not 64-aligned) require equal 32-aligned splits
    // so repack_and_upload_row_k_slices can unpack and slice evenly across ranks.
    // All other FFN/MoE projections keep 64-aligned (4 cores * 16 lanes) splits so
    // uneven odd-multiple-of-64 dimensions (e.g. 2880 -> [1472, 1408], 704 -> [384, 320])
    // stay compatible with sliced MoE layouts (N % 64 == 0) and 4-core tiling.
    if (down_uses_sub_block_k_slice && n_ranks > 1u &&
        (split_dim % static_cast<int64_t>(n_ranks)) == 0 &&
        ((split_dim / static_cast<int64_t>(n_ranks)) % 64) != 0 &&
        ((split_dim / static_cast<int64_t>(n_ranks)) % 32) == 0) {
        return 32u;
    }
    return 64u;
}

GqaShardDecision validate_tp_gqa_sharding(uint32_t n_heads, uint32_t n_kv_heads, uint32_t n_ranks) {
    if (n_ranks <= 1u) {
        return {true, 1u, {}};
    }
    if (n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u) {
        return {false, 1u,
                "invalid GQA head geometry (n_heads=" + std::to_string(n_heads) +
                    ", n_kv_heads=" + std::to_string(n_kv_heads) + ")"};
    }
    if ((n_heads % n_ranks) != 0u) {
        return {false, 1u,
                "n_heads=" + std::to_string(n_heads) +
                    " is not divisible by TP n_ranks=" + std::to_string(n_ranks)};
    }
    if ((n_kv_heads % n_ranks) == 0u) {
        return {true, 1u, {}};
    }
    if ((n_ranks % n_kv_heads) == 0u) {
        return {true, n_ranks / n_kv_heads, {}};
    }
    return {false, 1u,
            "GQA n_heads=" + std::to_string(n_heads) + ", n_kv_heads=" +
                std::to_string(n_kv_heads) + " cannot map uniformly to TP n_ranks=" +
                std::to_string(n_ranks) + " without breaking global Q->KV head pairing"};
}

std::optional<uint32_t> parse_blk_layer_index(const char* name) {
    if (!name || std::strncmp(name, "blk.", 4) != 0) return std::nullopt;
    const char* p = name + 4;
    if (*p < '0' || *p > '9') return std::nullopt;
    uint32_t v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10u + static_cast<uint32_t>(*p - '0');
        ++p;
    }
    if (*p != '.') return std::nullopt;
    return v;
}

std::optional<uint32_t> parse_cache_layer_index(const char* name) {
    if (!name || std::strncmp(name, "cache_", 6) != 0) return std::nullopt;
    const char* tag = std::strstr(name, "_l");
    if (!tag) return std::nullopt;
    const char* last = tag;
    while (const char* nxt = std::strstr(last + 2, "_l")) last = nxt;
    const char* p = last + 2;
    if (*p < '0' || *p > '9') return std::nullopt;
    uint32_t v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10u + static_cast<uint32_t>(*p - '0');
        ++p;
    }
    if (*p != '\0') return std::nullopt;
    return v;
}

bool is_nextn_tensor_name(const char* name) {
    return name && std::strstr(name, ".nextn.") != nullptr;
}

TensorShardKind classify_tp_weight_tensor(const char* name,
                                          ggml_type type,
                                          const int64_t ne[4],
                                          uint32_t n_ranks,
                                          bool ffn_only,
                                          bool has_separate_output_weight) {
    if (!name || n_ranks <= 1u) return TensorShardKind::Replicated;
    const std::string s(name);

    if (s == "output.weight" || (!has_separate_output_weight && s == "token_embd.weight")) {
        if (is_aligned_shardable(ne[1], n_ranks, 16u)) {
            return TensorShardKind::ColSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (s == "output.bias") {
        if (is_aligned_shardable(ne[0], n_ranks, 16u)) {
            return TensorShardKind::GdnHead1dSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (!parse_blk_layer_index(name).has_value() || is_nextn_tensor_name(name)) {
        return TensorShardKind::Replicated;
    }

    if (ends_with(s, ".ffn_gate_up_exps.weight")) {
        if ((ne[1] % 2) == 0 && is_aligned_shardable(ne[1] / 2, n_ranks, 64u)) {
            return TensorShardKind::GateUpExpsSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".ffn_gate.weight") || ends_with(s, ".ffn_up.weight") ||
        ends_with(s, ".ffn_gate_exps.weight") || ends_with(s, ".ffn_up_exps.weight") ||
        ends_with(s, ".ffn_gate_shexp.weight") || ends_with(s, ".ffn_up_shexp.weight")) {
        if (is_aligned_shardable(ne[1], n_ranks, 64u)) {
            return TensorShardKind::ColSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".ffn_gate_exps.bias") || ends_with(s, ".ffn_up_exps.bias")) {
        if (is_aligned_shardable(ne[0], n_ranks, 64u)) {
            return TensorShardKind::RowSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".ffn_down.weight") || ends_with(s, ".ffn_down_exps.weight") ||
        ends_with(s, ".ffn_down_shexp.weight")) {
        if (k_divisible_for_row_split(type, ne[0], n_ranks)) {
            return TensorShardKind::RowSplit;
        }
        return TensorShardKind::Replicated;
    }

    if (ffn_only) {
        return TensorShardKind::Replicated;
    }

    if (ends_with(s, ".attn_q.weight") || ends_with(s, ".attn_k.weight") ||
        ends_with(s, ".attn_v.weight") || ends_with(s, ".attn_gate.weight") ||
        ends_with(s, ".ssm_alpha.weight") || ends_with(s, ".ssm_beta.weight")) {
        if (ne[1] >= static_cast<int64_t>(n_ranks) &&
            (ne[1] % static_cast<int64_t>(n_ranks)) == 0) {
            return TensorShardKind::ColSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".attn_q.bias") || ends_with(s, ".attn_k.bias") ||
        ends_with(s, ".attn_v.bias") || ends_with(s, ".attn_gate.bias") ||
        ends_with(s, ".attn_sinks.weight") ||
        ends_with(s, ".ssm_a") || ends_with(s, ".ssm_dt.bias")) {
        if (ne[0] >= static_cast<int64_t>(n_ranks) &&
            (ne[0] % static_cast<int64_t>(n_ranks)) == 0) {
            return TensorShardKind::GdnHead1dSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".attn_qkv_gate.weight")) {
        if (ne[1] >= static_cast<int64_t>(n_ranks) &&
            (ne[1] % static_cast<int64_t>(n_ranks)) == 0) {
            return TensorShardKind::GdnQkvZSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".ssm_beta_alpha.weight")) {
        if (ne[1] >= static_cast<int64_t>(2u * n_ranks) &&
            (ne[1] % static_cast<int64_t>(2u * n_ranks)) == 0) {
            return TensorShardKind::GdnBetaAlphaSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".attn_qkv.weight")) {
        if (ne[1] >= static_cast<int64_t>(n_ranks) &&
            (ne[1] % static_cast<int64_t>(n_ranks)) == 0) {
            return TensorShardKind::GdnQkvSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".ssm_conv1d.weight")) {
        if (ne[1] >= static_cast<int64_t>(n_ranks) &&
            (ne[1] % static_cast<int64_t>(n_ranks)) == 0) {
            return TensorShardKind::GdnConvSplit;
        }
        return TensorShardKind::Replicated;
    }
    if (ends_with(s, ".attn_output.weight") || ends_with(s, ".ssm_out.weight")) {
        if (k_divisible_for_row_split(type, ne[0], n_ranks)) {
            return TensorShardKind::RowSplit;
        }
        return TensorShardKind::Replicated;
    }
    return TensorShardKind::Replicated;
}

TensorShardKind classify_tp_cache_tensor(const char* name,
                                         const int64_t ne[4],
                                         uint32_t n_ranks,
                                         bool ffn_only) {
    if (!name || n_ranks <= 1u || ffn_only) return TensorShardKind::Replicated;
    if (!parse_cache_layer_index(name).has_value()) return TensorShardKind::Replicated;
    const std::string s(name);
    if (contains_substr(s, "idx_") || contains_substr(s, "ple_")) {
        return TensorShardKind::Replicated;
    }
    if (contains_substr(s, "k_l") || contains_substr(s, "v_l")) {
        if (ne[0] >= static_cast<int64_t>(n_ranks) &&
            (ne[0] % static_cast<int64_t>(n_ranks)) == 0) {
            return TensorShardKind::KvHeadSplit;
        }
    }
    if (contains_substr(s, "_r_l") || contains_substr(s, "_s_l") ||
        contains_substr(s, "_spk_l") || contains_substr(s, "_spv_l") ||
        contains_substr(s, "_spgb_l")) {
        if (ne[0] >= static_cast<int64_t>(n_ranks) &&
            (ne[0] % static_cast<int64_t>(n_ranks)) == 0) {
            return TensorShardKind::GdnStateSplit;
        }
    }
    return TensorShardKind::Replicated;
}

void extract_row_k_slice(const uint8_t* src,
                         ggml_type type,
                         uint32_t K_full,
                         uint32_t N_rows,
                         uint32_t k_start,
                         uint32_t k_len,
                         std::vector<uint8_t>& dst) {
    const uint32_t blck = std::max<uint32_t>(1u, static_cast<uint32_t>(ggml_blck_size(type)));
    const size_t tsz = ggml_type_size(type);
    if ((K_full % blck) != 0 || (k_start % blck) != 0 || (k_len % blck) != 0 ||
        k_start + k_len > K_full) {
        throw std::invalid_argument("extract_row_k_slice: unaligned or out-of-range K slice");
    }
    const size_t src_row_b = static_cast<size_t>(K_full / blck) * tsz;
    const size_t dst_row_b = static_cast<size_t>(k_len / blck) * tsz;
    const size_t col_off_b = static_cast<size_t>(k_start / blck) * tsz;
    dst.resize(static_cast<size_t>(N_rows) * dst_row_b);
    for (uint32_t r = 0; r < N_rows; ++r) {
        std::memcpy(dst.data() + static_cast<size_t>(r) * dst_row_b,
                    src + static_cast<size_t>(r) * src_row_b + col_off_b,
                    dst_row_b);
    }
}

} // namespace cv84x6::backend
