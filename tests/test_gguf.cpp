#include "cv84x6/gguf.hpp"
#include "../src/embedding_rows.hpp"
#include "../src/iq4_pack.hpp"
#include "../src/lookup_warmup.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include <unistd.h>

using namespace cv84x6;

TEST_CASE(lazy_lookup_warmup_is_bounded_and_optional) {
    detail::LookupWarmup warm;
    std::vector<uint8_t> table(1u << 20);
    auto* base = table.data() + 7;
    const uintptr_t start = reinterpret_cast<uintptr_t>(base);
    const auto bytes = table.size() - 7;
    uintptr_t next = start & ~uintptr_t(4095);
    size_t calls = 0;
    auto hint = [&](uintptr_t addr, size_t span) {
        ASSERT_EQ(addr, next);
        ASSERT_EQ(addr % 4096, 0u);
        ASSERT_TRUE(span <= (128u << 10));
        next = addr + span;
        ++calls;
        return true;
    };
    ASSERT_EQ(warm.request(base, bytes, 0, 4096, hint), 0u);
    ASSERT_EQ(warm.request(base, bytes, bytes - 1, 4096, hint), 0u);
    ASSERT_EQ(warm.request(base, bytes, bytes, 0, hint), 0u);
    ASSERT_EQ(calls, 0u);
    ASSERT_EQ(warm.request(base, bytes, bytes, 4096, hint), bytes);
    ASSERT_EQ(next, start + bytes);
    ASSERT_TRUE(calls >= 8u);
    ASSERT_EQ(warm.request(base, bytes, bytes, 4096, hint), 0u);
    size_t failed = 0;
    ASSERT_EQ(warm.request(base, bytes - 1, bytes, 4096, [&](uintptr_t, size_t) {
        ++failed;
        return false;
    }), 0u);
    ASSERT_EQ(failed, 1u);
}

TEST_CASE(lookup_rows_keep_rne_scaling_padding_and_original_order) {
    detail::WorkerPool workers;
    std::mt19937 rng(3645);
    constexpr uint32_t width = 128, rows = 353;
    for (auto type : {GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::IQ4_NL}) {
        size_t elems, bytes;
        ggml_type_block_info(type, elems, bytes);
        const size_t stride = width / elems * bytes + 8;
        std::vector<uint8_t> table(rows * stride, 0xff);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t b = 0; b < width / elems; ++b) {
                auto* block = table.data() + row * stride + b * bytes;
                // Include signed zeros and subnormal scales.
                uint16_t h = uint16_t((rng() % 0x7c00u) | ((b & 1u) << 15));
                if (row < 2) h = uint16_t(row | ((b & 1u) << 15));
                std::memcpy(block, &h, 2);
                for (size_t i = 2; i < bytes; ++i) block[i] = uint8_t(i + row + b);
            }
        }
        for (uint32_t len : {1u, 17u, 32u, 95u, 96u, 2049u}) {
            std::vector<int32_t> ids(len);
            for (uint32_t i = 0; i < len; ++i)
                ids[i] = i % 5 == 0 ? 1 : (i % 5 == 1 ? 0 : int32_t(rng() % (rows + 30)) - 15);
            for (float scale : {1.0f, -0.03125f}) {
                std::vector<uint16_t> out(size_t(len) * width, 0x7fff);
                detail::gather_embedding_rows(workers, table.data(), rows, stride, type,
                                              ids.data(), len, width, scale, out.data());
                for (size_t i = 0; i < len; ++i) {
                    const bool ok = ids[i] >= 0 && uint32_t(ids[i]) < rows;
                    if (ok) {
                        const auto ref = dequantize_raw_to_f32(table.data() + ids[i] * stride, width, type);
                        for (uint32_t j = 0; j < width; ++j)
                            ASSERT_EQ(out[i * width + j], f32_to_bf16(ref[j] * scale));
                    } else {
                        for (uint32_t j = 0; j < width; ++j) ASSERT_EQ(out[i * width + j], 0u);
                    }
                }
            }
        }
    }
}

namespace {

void push_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
}

template <typename T>
void push_pod(std::vector<uint8_t>& buf, T v) {
    push_bytes(buf, &v, sizeof(T));
}

void push_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
    push_pod<uint64_t>(buf, s.size());
    push_bytes(buf, s.data(), s.size());
}

void pack_q4k_scales_mins(const uint8_t sc[8], const uint8_t m[8], uint8_t out[12]) {
    std::memset(out, 0, 12);
    for (int j = 0; j < 4; ++j) {
        out[j] = sc[j] & 63u;
        out[j + 4] = m[j] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        out[j + 4] = static_cast<uint8_t>((sc[j] & 0x0Fu) | ((m[j] & 0x0Fu) << 4));
        out[j - 4] |= static_cast<uint8_t>(((sc[j] >> 4) & 0x03u) << 6);
        out[j]     |= static_cast<uint8_t>(((m[j] >> 4) & 0x03u) << 6);
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    ASSERT_EQ(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]));
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

double rel_l2_err(const std::vector<float>& ref, const std::vector<float>& cand) {
    ASSERT_EQ(ref.size(), cand.size());
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = static_cast<double>(cand[i]) - static_cast<double>(ref[i]);
        se += d * d;
        sr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(se / (sr + 1e-12));
}

} // namespace

TEST_CASE(gguf_invalid_metadata_releases_mapping_and_allows_reopen) {
    std::vector<uint8_t> header;
    push_bytes(header, "GGUF", 4);
    push_pod<uint32_t>(header, 3);
    push_pod<uint64_t>(header, UINT64_MAX);
    push_pod<uint64_t>(header, 0);
    GgufFile file;
    std::string err;
    ASSERT_TRUE(!file.open_memory(header, &err));
    ASSERT_TRUE(!file.is_open());

    struct TempFile {
        char path[32] = "gguf-invalid-XXXXXX";
        int fd = mkstemp(path);
        ~TempFile() {
            if (fd >= 0) {
                ::close(fd);
                ::unlink(path);
            }
        }
    } tmp;
    ASSERT_TRUE(tmp.fd >= 0);
    ASSERT_EQ(::write(tmp.fd, header.data(), header.size()), static_cast<ssize_t>(header.size()));
    ASSERT_TRUE(!file.open(tmp.path, &err));
    ASSERT_TRUE(!file.is_open());
    ASSERT_EQ(file.tensor_count(), 0u);

    const uint64_t count = 1;
    std::memcpy(header.data() + 8, &count, sizeof(count));
    push_gguf_str(header, "tensor");
    push_pod<uint32_t>(header, 1);
    push_pod<uint64_t>(header, 1);
    push_pod<uint32_t>(header, static_cast<uint32_t>(GgmlType::F32));
    push_pod<uint64_t>(header, UINT64_MAX);
    header.resize(align_up_sz(header.size(), 32) + 4);
    ASSERT_TRUE(!file.open_memory(header, &err));
    ASSERT_TRUE(!file.is_open());
    std::memset(header.data() + 8, 0, sizeof(count));
    ASSERT_TRUE(file.open_memory(header, &err));
    ASSERT_TRUE(file.is_open());
}

TEST_CASE(test_synthetic_gguf_v3_parse_and_tokenizer) {
    std::vector<uint8_t> buf;
    push_bytes(buf, "GGUF", 4);
    push_pod<uint32_t>(buf, 3);  // version 3
    push_pod<uint64_t>(buf, 2);  // n_tensors
    push_pod<uint64_t>(buf, 11); // n_kv

    // KVs
    push_gguf_str(buf, "general.architecture"); push_pod<uint32_t>(buf, 8); push_gguf_str(buf, "qwen3");
    push_gguf_str(buf, "general.name");         push_pod<uint32_t>(buf, 8); push_gguf_str(buf, "MiniQwen3");
    push_gguf_str(buf, "qwen3.block_count");    push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, 28);
    push_gguf_str(buf, "qwen3.embedding_length"); push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, 1024);
    push_gguf_str(buf, "qwen3.feed_forward_length"); push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, 3072);
    push_gguf_str(buf, "qwen3.attention.head_count"); push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, 16);
    push_gguf_str(buf, "qwen3.attention.head_count_kv"); push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, 8);
    push_gguf_str(buf, "qwen3.rope.freq_base"); push_pod<uint32_t>(buf, 6); push_pod<float>(buf, 1000000.0f);
    push_gguf_str(buf, "qwen3.attention.layer_norm_rms_epsilon"); push_pod<uint32_t>(buf, 6); push_pod<float>(buf, 1e-6f);
    push_gguf_str(buf, "tokenizer.ggml.eos_token_id"); push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, 151645);
    // tokenizer.ggml.tokens array of 3 strings
    push_gguf_str(buf, "tokenizer.ggml.tokens");
    push_pod<uint32_t>(buf, 9); // Array
    push_pod<uint32_t>(buf, 8); // String
    push_pod<uint64_t>(buf, 3);
    push_gguf_str(buf, "<unk>");
    push_gguf_str(buf, "hello");
    push_gguf_str(buf, "world");

    // Tensor 0: F32 [4]
    push_gguf_str(buf, "norm.weight");
    push_pod<uint32_t>(buf, 1);
    push_pod<uint64_t>(buf, 4);
    push_pod<uint32_t>(buf, static_cast<uint32_t>(GgmlType::F32));
    push_pod<uint64_t>(buf, 0);

    // Tensor 1: BF16 [2, 4] (gguf dims [4, 2])
    push_gguf_str(buf, "proj.weight");
    push_pod<uint32_t>(buf, 2);
    push_pod<uint64_t>(buf, 4);
    push_pod<uint64_t>(buf, 2);
    push_pod<uint32_t>(buf, static_cast<uint32_t>(GgmlType::BF16));
    push_pod<uint64_t>(buf, 32);

    // Align to 32 bytes
    buf.resize(align_up_sz(buf.size(), 32), 0);
    // Tensor 0 data (16B) + padding (16B)
    float f32_vals[4] = {1.0f, -2.5f, 3.25f, 0.0f};
    push_bytes(buf, f32_vals, sizeof(f32_vals));
    buf.resize(buf.size() + 16, 0);
    // Tensor 1 data (8 BF16 = 16B)
    for (int i = 0; i < 8; ++i) push_pod<uint16_t>(buf, f32_to_bf16(static_cast<float>(i) * 0.5f));

    GgufFile gf;
    std::string err;
    ASSERT_TRUE(gf.open_memory(buf, &err));
    ASSERT_EQ(gf.version(), 3u);
    ASSERT_EQ(gf.tensor_count(), 2u);
    ASSERT_EQ(gf.model_config().architecture, "qwen3");
    ASSERT_EQ(gf.model_config().n_layers, 28u);
    ASSERT_EQ(gf.model_config().hidden_size, 1024u);
    ASSERT_EQ(gf.model_config().ffn_size, 3072u);
    ASSERT_EQ(gf.model_config().n_heads, 16u);
    ASSERT_EQ(gf.model_config().n_kv_heads, 8u);
    ASSERT_NEAR(gf.model_config().rope_theta, 1000000.0f, 1e-2);
    ASSERT_EQ(gf.tokenizer_meta().vocab_size, 3u);
    ASSERT_EQ(gf.tokenizer_meta().eos_token_id, 151645u);

    std::vector<std::string> toks;
    ASSERT_TRUE(gf.read_tokenizer_tokens(toks, &err));
    ASSERT_EQ(toks.size(), 3u);
    ASSERT_EQ(toks[1], "hello");

    const auto* t0 = gf.find_tensor("norm.weight");
    ASSERT_TRUE(t0 != nullptr);
    auto d0 = dequantize_tensor_to_f32(*t0);
    ASSERT_EQ(d0.size(), 4u);
    ASSERT_NEAR(d0[1], -2.5f, 1e-6);

    const auto* t1 = gf.find_tensor("proj.weight");
    ASSERT_TRUE(t1 != nullptr);
    ASSERT_EQ(t1->shape[0], 2u);
    ASSERT_EQ(t1->shape[1], 4u);
    auto d1 = dequantize_tensor_to_f32(*t1);
    ASSERT_NEAR(d1[7], 3.5f, 1e-4);
}

TEST_CASE(test_q4k_repack_zero_requant_and_sc0_edge_cases) {
    // 4 rows x 256 cols = 4 Q4_K blocks (144 bytes each)
    const uint32_t N = 4, K = 256;
    std::vector<uint8_t> raw(N * 144, 0);
    std::mt19937 rng(12345);

    for (uint32_t r = 0; r < N; ++r) {
        uint8_t* blk = raw.data() + r * 144;
        uint16_t d = f32_to_f16(0.025f * (r + 1));
        uint16_t dmin = f32_to_f16(0.015f * (r + 1));
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);

        uint8_t sc[8], m[8];
        for (int g = 0; g < 8; ++g) {
            sc[g] = static_cast<uint8_t>((rng() % 63) + 1);
            m[g] = static_cast<uint8_t>(rng() % 64);
        }
        // Inject explicit edge cases in row 0:
        //   group 0: sc == 0 && m == 0  (exact zero sub-block)
        //   group 1: sc == 0 && m != 0  (exact non-zero constant -dmin*m!)
        if (r == 0) {
            sc[0] = 0; m[0] = 0;
            sc[1] = 0; m[1] = 17;
        }
        pack_q4k_scales_mins(sc, m, blk + 4);
        for (int i = 0; i < 128; ++i) {
            blk[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }

    auto ref = dequantize_raw_to_f32(raw.data(), N * K, GgmlType::Q4_K);
    auto packed = repack_q4k_to_dq2_w4_g32(raw.data(), N, K);
    auto sim = simulate_dq2_to_f32(packed);

    // Check edge case group 0 (all zeros)
    for (int i = 0; i < 32; ++i) {
        ASSERT_EQ(ref[i], 0.0f);
        ASSERT_EQ(sim[i], 0.0f);
    }
    // Check edge case group 1 (sc==0 && m==17 -> constant -dmin*17)
    float expected_const = -f16_to_f32(f32_to_f16(0.015f)) * 17.0f;
    for (int i = 32; i < 64; ++i) {
        ASSERT_NEAR(ref[i], expected_const, 1e-6);
        ASSERT_NEAR(sim[i], expected_const, std::fabs(expected_const) * 0.01);
    }

    double cos = cosine_sim(ref, sim);
    double rel = rel_l2_err(ref, sim);
    ASSERT_TRUE(cos >= 0.9999);
    ASSERT_TRUE(rel <= 0.006);
}

TEST_CASE(test_q6k_repack_to_dq2_w8_g32) {
    const uint32_t N = 8, K = 256;
    std::vector<uint8_t> raw(N * 210, 0);
    std::mt19937 rng(54321);

    for (uint32_t r = 0; r < N; ++r) {
        uint8_t* blk = raw.data() + r * 210;
        for (int i = 0; i < 192; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 16; ++i) {
            int8_t s = static_cast<int8_t>(static_cast<int>(rng() % 120) - 60);
            if (r == 0 && (i == 0 || i == 1)) s = 0; // zero group edge case
            blk[192 + i] = static_cast<uint8_t>(s);
        }
        uint16_t d = f32_to_f16(0.005f * (r + 1));
        std::memcpy(blk + 208, &d, 2);
    }

    auto ref = dequantize_raw_to_f32(raw.data(), N * K, GgmlType::Q6_K);
    auto packed = repack_q6k_to_dq2_w8_g32(raw.data(), N, K);
    auto sim = simulate_dq2_to_f32(packed);

    double cos = cosine_sim(ref, sim);
    double rel = rel_l2_err(ref, sim);
    ASSERT_TRUE(cos >= 0.9999);
    ASSERT_TRUE(rel <= 0.008);
}

TEST_CASE(test_q4_0_q4_1_q8_0_repack_accuracy) {
    std::mt19937 rng(999);
    const uint32_t N = 4, K = 128;

    // Q4_0
    std::vector<uint8_t> raw_q40((N * K / 32) * 18, 0);
    for (size_t b = 0; b < N * K / 32; ++b) {
        uint16_t d = f32_to_f16(0.03f);
        std::memcpy(raw_q40.data() + b * 18, &d, 2);
        for (int i = 0; i < 16; ++i) raw_q40[b * 18 + 2 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    auto ref40 = dequantize_raw_to_f32(raw_q40.data(), N * K, GgmlType::Q4_0);
    auto sim40 = simulate_dq2_to_f32(repack_q4_0_to_dq2_w4_g32(raw_q40.data(), N, K));
    ASSERT_TRUE(cosine_sim(ref40, sim40) >= 0.9999);

    // Q4_1 (including d==0 && m!=0 edge case on block 0)
    std::vector<uint8_t> raw_q41((N * K / 32) * 20, 0);
    for (size_t b = 0; b < N * K / 32; ++b) {
        uint16_t d = f32_to_f16(b == 0 ? 0.0f : 0.04f);
        uint16_t m = f32_to_f16(b == 0 ? 0.5f : -0.25f);
        std::memcpy(raw_q41.data() + b * 20, &d, 2);
        std::memcpy(raw_q41.data() + b * 20 + 2, &m, 2);
        for (int i = 0; i < 16; ++i) raw_q41[b * 20 + 4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    auto ref41 = dequantize_raw_to_f32(raw_q41.data(), N * K, GgmlType::Q4_1);
    auto sim41 = simulate_dq2_to_f32(repack_q4_1_to_dq2_w4_g32(raw_q41.data(), N, K));
    ASSERT_TRUE(cosine_sim(ref41, sim41) >= 0.9999);

    // Q8_0
    std::vector<uint8_t> raw_q80((N * K / 32) * 34, 0);
    for (size_t b = 0; b < N * K / 32; ++b) {
        uint16_t d = f32_to_f16(0.01f);
        std::memcpy(raw_q80.data() + b * 34, &d, 2);
        for (int i = 0; i < 32; ++i) raw_q80[b * 34 + 2 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    auto ref80 = dequantize_raw_to_f32(raw_q80.data(), N * K, GgmlType::Q8_0);
    auto sim80 = simulate_dq2_to_f32(repack_q8_0_to_dq2_w8_g32(raw_q80.data(), N, K));
    ASSERT_TRUE(cosine_sim(ref80, sim80) >= 0.9999);

    // Q5_K (including sc==0 && m!=0 edge case on sub-block 0 of block 0)
    const uint32_t K5 = 256;
    const size_t n_q5k_blks = (N * K5) / 256;
    std::vector<uint8_t> raw_q5k(n_q5k_blks * 176, 0);
    for (size_t b = 0; b < n_q5k_blks; ++b) {
        uint8_t* blk = raw_q5k.data() + b * 176;
        uint16_t d = f32_to_f16(0.025f);
        uint16_t dmin = f32_to_f16(0.015f);
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        if (b == 0) {
            // Force sc[0]=0, m[0]=17
            blk[4] = static_cast<uint8_t>(blk[4] & 0xC0u);
            blk[8] = static_cast<uint8_t>((blk[8] & 0xC0u) | 17u);
        }
        for (int i = 0; i < 32 + 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    auto ref5k = dequantize_raw_to_f32(raw_q5k.data(), N * K5, GgmlType::Q5_K);
    auto packed5k = repack_q5k_to_dq2_w8_g32(raw_q5k.data(), N, K5);
    ASSERT_EQ(packed5k.weight_bits, 8u);
    ASSERT_EQ(packed5k.group_size, 32u);
    auto sim5k = simulate_dq2_to_f32(packed5k);
    ASSERT_TRUE(cosine_sim(ref5k, sim5k) >= 0.9999);
    ASSERT_TRUE(rel_l2_err(ref5k, sim5k) <= 0.005);

    // Compact Q5_K -> W5-g32 split-plane (zero secondary quantization, bit-exact match vs W8-g32 sim!)
    auto packed5k_w5 = repack_q5k_to_dq2_w5_g32(raw_q5k.data(), N, K5);
    ASSERT_EQ(packed5k_w5.weight_bits, 5u);
    ASSERT_EQ(packed5k_w5.group_size, 32u);
    ASSERT_EQ(packed5k_w5.plane0_k_bytes(), K5 / 2u);
    ASSERT_EQ(packed5k_w5.plane1_k_bytes(), K5 / 8u);
    ASSERT_EQ(packed5k_w5.weights.size(), static_cast<size_t>(N) * (K5 / 2u + K5 / 8u));
    auto sim5k_w5 = simulate_dq2_to_f32(packed5k_w5);
    ASSERT_TRUE(cosine_sim(ref5k, sim5k_w5) >= 0.9999);
    ASSERT_TRUE(rel_l2_err(ref5k, sim5k_w5) <= 0.005);
    for (size_t i = 0; i < sim5k.size(); ++i) {
        ASSERT_NEAR(sim5k[i], sim5k_w5[i], 1e-6f);
    }

    // Compact Q6_K -> W6-g16 split-plane (zero secondary quantization, native g16 BF16 scales!)
    const size_t n_q6k_blks = (N * K5) / 256;
    std::vector<uint8_t> raw_q6k(n_q6k_blks * 210, 0);
    for (size_t b = 0; b < n_q6k_blks; ++b) {
        uint8_t* blk = raw_q6k.data() + b * 210;
        for (int i = 0; i < 192; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 16; ++i) {
            int8_t s = static_cast<int8_t>(static_cast<int>(rng() % 120) - 60);
            if (b == 0 && i == 3) s = 0;
            blk[192 + i] = static_cast<uint8_t>(s);
        }
        uint16_t d = f32_to_f16(0.01f * (b + 1));
        std::memcpy(blk + 208, &d, 2);
    }
    auto ref6k = dequantize_raw_to_f32(raw_q6k.data(), N * K5, GgmlType::Q6_K);
    auto packed6k_w6 = repack_q6k_to_dq2_w6_g16(raw_q6k.data(), N, K5);
    ASSERT_EQ(packed6k_w6.weight_bits, 6u);
    ASSERT_EQ(packed6k_w6.group_size, 32u);
    ASSERT_EQ(packed6k_w6.plane0_k_bytes(), K5 / 2u);
    ASSERT_EQ(packed6k_w6.plane1_k_bytes(), K5 / 4u);
    ASSERT_EQ(packed6k_w6.weights.size(), static_cast<size_t>(N) * (K5 / 2u + K5 / 4u));
    auto sim6k_w6 = simulate_dq2_to_f32(packed6k_w6);
    ASSERT_TRUE(cosine_sim(ref6k, sim6k_w6) >= 0.99995);
    ASSERT_TRUE(rel_l2_err(ref6k, sim6k_w6) <= 0.004);

    // Float -> dq2 W8-g32
    std::vector<float> fdata(N * K);
    for (size_t i = 0; i < fdata.size(); ++i) {
        fdata[i] = (static_cast<float>(rng() % 2000u) - 1000.0f) * 1e-3f;
    }
    auto sim_f = simulate_dq2_to_f32(repack_float_to_dq2_w8_g32(fdata.data(), N, K));
    ASSERT_TRUE(cosine_sim(fdata, sim_f) >= 0.9998);
}

TEST_CASE(test_qwen35_real_gguf_if_present) {
    const std::string path = "/tmp/cv84x6_gguf_q35/Qwen3.5-4B-Q4_K_M.gguf";
    std::ifstream probe(path);
    if (!probe.good()) {
        std::printf("    (skipping real Qwen3.5-4B GGUF check: %s not present)\n", path.c_str());
        return;
    }
    probe.close();

    GgufFile gf;
    std::string err;
    ASSERT_TRUE(gf.open(path, &err));
    const auto& mc = gf.model_config();
    ASSERT_EQ(mc.architecture, "qwen35");
    ASSERT_TRUE(mc.has_gdn_hybrid());
    ASSERT_EQ(mc.n_layers, 32u);
    ASSERT_EQ(mc.hidden_size, 2560u);
    ASSERT_EQ(mc.ffn_size, 9216u);
    ASSERT_EQ(mc.n_heads, 16u);
    ASSERT_EQ(mc.n_kv_heads, 4u);
    ASSERT_EQ(mc.head_dim, 256u);
    ASSERT_EQ(mc.effective_rotary_dim(), 64u);
    ASSERT_EQ(mc.full_attention_interval, 4u);
    ASSERT_EQ(mc.ssm_conv_kernel, 4u);
    ASSERT_EQ(mc.ssm_state_size, 128u);
    ASSERT_EQ(mc.ssm_group_count, 16u);
    ASSERT_EQ(mc.ssm_time_step_rank, 32u);
    ASSERT_EQ(mc.ssm_inner_size, 4096u);
    ASSERT_EQ(gf.tokenizer_meta().vocab_size, 248320u);

    uint32_t gdn_cnt = 0, fa_cnt = 0;
    for (uint32_t l = 0; l < 32u; ++l) {
        if (mc.is_gdn_layer(l)) gdn_cnt++;
        else fa_cnt++;
    }
    ASSERT_EQ(gdn_cnt, 24u);
    ASSERT_EQ(fa_cnt, 8u);
    ASSERT_TRUE(mc.is_gdn_layer(0));
    ASSERT_TRUE(!mc.is_gdn_layer(3));

    // Check Q5_K, Q4_K, Q6_K, Q8_0 repacking accuracy on real Qwen3.5-4B tensors
    for (const char* tname : {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight",
                              "blk.0.ssm_alpha.weight", "blk.0.ssm_out.weight",
                              "blk.3.attn_q.weight", "blk.3.attn_v.weight",
                              "blk.0.ffn_down.weight"}) {
        const auto* info = gf.find_tensor(tname);
        ASSERT_TRUE(info != nullptr);
        auto ref = dequantize_tensor_to_f32(*info);
        auto packed = repack_tensor_to_dq2(*info);
        auto sim = simulate_dq2_to_f32(packed);
        double cos = cosine_sim(ref, sim);
        double rel = rel_l2_err(ref, sim);
        std::printf("    [Qwen3.5 GGUF] %-26s (%s %ux%u) -> dq2 W%u-g%u: cos=%.6f relL2=%.5f\n",
                    tname, ggml_type_name(info->type), packed.N, packed.K,
                    packed.weight_bits, packed.group_size, cos, rel);
        ASSERT_TRUE(cos >= 0.9999);
        ASSERT_TRUE(rel <= 0.008);
    }
}

TEST_CASE(test_real_qwen3_06b_gguf_if_present) {
    const char* env_path = std::getenv("CV84X6_TEST_GGUF_PATH");
    if (!env_path || env_path[0] == '\0') {
        std::printf("    (skipping real GGUF check: set CV84X6_TEST_GGUF_PATH to enable)\n");
        return;
    }
    std::string path(env_path);
    std::ifstream probe(path);
    if (!probe.good()) {
        std::printf("    (skipping real GGUF check: %s not present)\n", path.c_str());
        return;
    }
    probe.close();

    GgufFile gf;
    std::string err;
    ASSERT_TRUE(gf.open(path, &err));
    ASSERT_EQ(gf.version(), 3u);
    ASSERT_EQ(gf.model_config().architecture, "qwen3");
    ASSERT_EQ(gf.model_config().n_layers, 28u);
    ASSERT_EQ(gf.model_config().hidden_size, 1024u);
    ASSERT_EQ(gf.model_config().ffn_size, 3072u);
    ASSERT_EQ(gf.model_config().n_heads, 16u);
    ASSERT_EQ(gf.model_config().n_kv_heads, 8u);
    ASSERT_EQ(gf.model_config().head_dim, 128u);
    ASSERT_EQ(gf.tokenizer_meta().vocab_size, 151936u);

    // Check real Q4_K and Q6_K layers
    for (const char* tname : {"blk.0.attn_q.weight", "blk.0.ffn_gate.weight",
                              "blk.0.attn_output.weight", "blk.0.attn_v.weight",
                              "blk.0.ffn_down.weight"}) {
        const auto* info = gf.find_tensor(tname);
        ASSERT_TRUE(info != nullptr);
        auto ref = dequantize_tensor_to_f32(*info);
        auto packed = repack_tensor_to_dq2(*info);
        auto sim = simulate_dq2_to_f32(packed);
        double cos = cosine_sim(ref, sim);
        double rel = rel_l2_err(ref, sim);
        std::printf("    [Real GGUF] %-26s (%s %ux%u) -> dq2 W%u-g%u: cos=%.6f relL2=%.5f\n",
                    tname, ggml_type_name(info->type), packed.N, packed.K,
                    packed.weight_bits, packed.group_size, cos, rel);
        ASSERT_TRUE(cos >= 0.9999);
        ASSERT_TRUE(rel <= 0.008);
    }
}

TEST_CASE(test_sym_scale_2b_q4_0_q8_0_bit_exact) {
    std::mt19937 rng(20261220);
    const uint32_t N = 16, K = 512;

    // 1. Q4_0: 2B compact symmetric scale must match 4B scale_zp bit-for-bit
    std::vector<uint8_t> raw_q40((N * K / 32) * 18, 0);
    for (size_t b = 0; b < N * K / 32; ++b) {
        uint16_t d = f32_to_f16(0.01f + 0.0007f * static_cast<float>(b % 37));
        std::memcpy(raw_q40.data() + b * 18, &d, 2);
        for (int i = 0; i < 16; ++i) raw_q40[b * 18 + 2 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    auto p40_4b = repack_q4_0_to_dq2_w4_g32(raw_q40.data(), N, K, false);
    auto p40_2b = repack_q4_0_to_dq2_w4_g32(raw_q40.data(), N, K, true);
    ASSERT_TRUE(!p40_4b.has_sym_scale_2b());
    ASSERT_EQ(p40_4b.scale_elem_bytes(), 4u);
    ASSERT_TRUE(p40_2b.has_sym_scale_2b());
    ASSERT_EQ(p40_2b.sym_zp_bf16, kSymZpQ4_0);
    ASSERT_EQ(p40_2b.scale_elem_bytes(), 2u);
    ASSERT_EQ(p40_2b.scale_bf16.size(), static_cast<size_t>(N) * (K / 32));
    ASSERT_TRUE(p40_2b.scale_zp.empty());
    ASSERT_TRUE(p40_2b.weights == p40_4b.weights);
    auto sim40_4b = simulate_dq2_to_f32(p40_4b);
    auto sim40_2b = simulate_dq2_to_f32(p40_2b);
    ASSERT_EQ(sim40_4b.size(), sim40_2b.size());
    for (size_t i = 0; i < sim40_4b.size(); ++i) {
        ASSERT_EQ(sim40_4b[i], sim40_2b[i]);
    }

    // 2. Q8_0: 2B compact symmetric scale must match 4B scale_zp bit-for-bit
    std::vector<uint8_t> raw_q80((N * K / 32) * 34, 0);
    for (size_t b = 0; b < N * K / 32; ++b) {
        uint16_t d = f32_to_f16(0.005f + 0.0003f * static_cast<float>(b % 29));
        std::memcpy(raw_q80.data() + b * 34, &d, 2);
        for (int i = 0; i < 32; ++i) raw_q80[b * 34 + 2 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    auto p80_4b = repack_q8_0_to_dq2_w8_g32(raw_q80.data(), N, K, false);
    auto p80_2b = repack_q8_0_to_dq2_w8_g32(raw_q80.data(), N, K, true);
    ASSERT_TRUE(p80_2b.has_sym_scale_2b());
    ASSERT_EQ(p80_2b.sym_zp_bf16, kSymZpQ8_0);
    ASSERT_EQ(p80_2b.scale_elem_bytes(), 2u);
    ASSERT_EQ(p80_2b.scale_bf16.size(), static_cast<size_t>(N) * (K / 32));
    ASSERT_TRUE(p80_2b.scale_zp.empty());
    ASSERT_TRUE(p80_2b.weights == p80_4b.weights);
    auto sim80_4b = simulate_dq2_to_f32(p80_4b);
    auto sim80_2b = simulate_dq2_to_f32(p80_2b);
    for (size_t i = 0; i < sim80_4b.size(); ++i) {
        ASSERT_EQ(sim80_4b[i], sim80_2b[i]);
    }

    // 3. Parallel repack API with RepackOptions{compact_sym_scale=true} (N=1024 exercises multi-thread path)
    const uint32_t Np = 1024, Kp = 256;
    std::vector<uint8_t> raw_q40_p((Np * Kp / 32) * 18, 0);
    std::vector<uint8_t> raw_q80_p((Np * Kp / 32) * 34, 0);
    for (size_t b = 0; b < Np * Kp / 32; ++b) {
        uint16_t d4 = f32_to_f16(0.02f + 0.0005f * static_cast<float>(b % 31));
        std::memcpy(raw_q40_p.data() + b * 18, &d4, 2);
        for (int i = 0; i < 16; ++i) raw_q40_p[b * 18 + 2 + i] = static_cast<uint8_t>((b * 13 + i * 7) & 0xFFu);
        uint16_t d8 = f32_to_f16(0.01f + 0.0002f * static_cast<float>(b % 23));
        std::memcpy(raw_q80_p.data() + b * 34, &d8, 2);
        for (int i = 0; i < 32; ++i) raw_q80_p[b * 34 + 2 + i] = static_cast<uint8_t>((b * 17 + i * 5) & 0xFFu);
    }
    auto ref40_p = repack_q4_0_to_dq2_w4_g32(raw_q40_p.data(), Np, Kp, true);
    auto ref80_p = repack_q8_0_to_dq2_w8_g32(raw_q80_p.data(), Np, Kp, true);
    RepackOptions opt;
    opt.compact_sym_scale = true;
    GgufTensorInfo info40;
    info40.name = "test.q4_0";
    info40.ndim = 2;
    info40.gguf_dims = {Kp, Np};
    info40.shape = {Np, Kp};
    info40.type = GgmlType::Q4_0;
    info40.data = raw_q40_p.data();
    info40.nbytes = raw_q40_p.size();
    auto par40 = repack_tensor_to_dq2_parallel(info40, 4, opt);
    ASSERT_TRUE(par40.has_sym_scale_2b());
    ASSERT_EQ(par40.sym_zp_bf16, kSymZpQ4_0);
    ASSERT_TRUE(par40.scale_bf16 == ref40_p.scale_bf16);
    ASSERT_TRUE(par40.weights == ref40_p.weights);

    GgufTensorInfo info80;
    info80.name = "test.q8_0";
    info80.ndim = 2;
    info80.gguf_dims = {Kp, Np};
    info80.shape = {Np, Kp};
    info80.type = GgmlType::Q8_0;
    info80.data = raw_q80_p.data();
    info80.nbytes = raw_q80_p.size();
    auto par80 = repack_tensor_to_dq2_parallel(info80, 4, opt);
    ASSERT_TRUE(par80.has_sym_scale_2b());
    ASSERT_EQ(par80.sym_zp_bf16, kSymZpQ8_0);
    ASSERT_TRUE(par80.scale_bf16 == ref80_p.scale_bf16);
    ASSERT_TRUE(par80.weights == ref80_p.weights);
}

TEST_CASE(test_g128_exact_source_bits_and_simulation) {
    for (auto type : {GgmlType::Q4_0, GgmlType::Q8_0}) {
        const size_t stride = type == GgmlType::Q4_0 ? 18u : 34u;
        std::vector<uint8_t> bytes(16 * stride);
        for (size_t b = 0; b < 16; ++b) {
            const uint16_t scale = 0x3c00u + (b / 4) * 16u;
            std::memcpy(bytes.data() + b * stride, &scale, 2);
            for (size_t i = 2; i < stride; ++i) bytes[b * stride + i] = uint8_t(i + b);
        }
        ASSERT_TRUE(has_exact_g128_scales(type, bytes.data(), bytes.size(), 256));
        auto packed = type == GgmlType::Q4_0
            ? repack_q4_0_to_dq2_w4_g32(bytes.data(), 2, 256, true)
            : repack_q8_0_to_dq2_w8_g32(bytes.data(), 2, 256, true);
        auto reference = simulate_dq2_to_f32(packed);
        compact_g128_scales(packed.scale_bf16.data(), packed.scale_bf16.size());
        packed.scale_bf16.resize(4);
        packed.group_size = 128;
        auto folded = simulate_dq2_to_f32(packed);
        ASSERT_TRUE(std::memcmp(reference.data(), folded.data(), reference.size() * sizeof(float)) == 0);
        // Even a difference that rounds away in BF16 must reject the whole tensor.
        bytes[15 * stride] ^= 1;
        ASSERT_TRUE(!has_exact_g128_scales(type, bytes.data(), bytes.size(), 256));
        ASSERT_TRUE(!has_exact_g128_scales(type, bytes.data(), bytes.size() - 1, 256));
        ASSERT_TRUE(!has_exact_g128_scales(type, bytes.data(), bytes.size(), 64));
        ASSERT_TRUE(!has_exact_g128_scales(GgmlType::Q4_K, bytes.data(), bytes.size(), 256));
    }
}

TEST_CASE(test_iq4_direct_w5_repack_bit_exact) {
    auto ref_f32_to_w5 = [](const std::vector<float>& vals, uint32_t N, uint32_t K) {
        Dq2PackedWeight out;
        out.N = N;
        out.K = K;
        out.group_size = 32;
        out.weight_bits = 5;
        out.weight_signed = false;
        const size_t p0 = static_cast<size_t>(N) * (K / 2u);
        const size_t p1 = static_cast<size_t>(N) * (K / 8u);
        out.weights.assign(p0 + p1, 0);
        out.scale_zp.assign(static_cast<size_t>(N) * (K / 32u), 0);
        const size_t nb = (static_cast<size_t>(N) * K) / 256u;
        uint8_t q5[8][32];
        for (size_t b = 0; b < nb; ++b) {
            uint32_t* dst_q = out.scale_zp.data() + b * 8u;
            for (int g = 0; g < 8; ++g) {
                const float* gv = vals.data() + b * 256u + static_cast<size_t>(g) * 32u;
                float vmin = gv[0], vmax = gv[0];
                for (int i = 1; i < 32; ++i) {
                    if (gv[i] < vmin) vmin = gv[i];
                    if (gv[i] > vmax) vmax = gv[i];
                }
                const float range = vmax - vmin;
                if (range > 0.0f) {
                    const uint16_t sc_bf16 = f32_to_bf16(range / 31.0f);
                    const float sc_hw = bf16_to_f32(sc_bf16);
                    if (sc_hw == 0.0f) {
                        dst_q[g] = 0;
                        std::memset(q5[g], 0, 32u);
                    } else {
                        const float inv_sc = 1.0f / sc_hw;
                        const uint16_t zp_bf16 = f32_to_bf16(-vmin * inv_sc);
                        const float zp_hw = bf16_to_f32(zp_bf16);
                        dst_q[g] = pack_dq2_scale_zp(sc_bf16, zp_bf16);
                        for (int i = 0; i < 32; ++i) {
                            int qi = static_cast<int>(gv[i] * inv_sc + zp_hw + 0.5f);
                            if (qi < 0) qi = 0;
                            else if (qi > 31) qi = 31;
                            q5[g][i] = static_cast<uint8_t>(qi);
                        }
                    }
                } else if (vmin != 0.0f) {
                    dst_q[g] = pack_dq2_scale_zp(f32_to_bf16(vmin), f32_to_bf16(-1.0f));
                    std::memset(q5[g], 0, 32u);
                } else {
                    dst_q[g] = 0;
                    std::memset(q5[g], 0, 32u);
                }
            }
            uint8_t* dst_lo = out.weights.data() + b * 128u;
            uint8_t* dst_hi = out.weights.data() + p0 + b * 32u;
            std::memset(dst_hi, 0, 32u);
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 32; ++l) {
                    const uint8_t a = q5[2 * j][l];
                    const uint8_t c = q5[2 * j + 1][l];
                    dst_lo[j * 32 + l] = static_cast<uint8_t>((a & 0x0Fu) | ((c & 0x0Fu) << 4));
                    if (a & 16u) dst_hi[l] |= static_cast<uint8_t>(1u << (2 * j));
                    if (c & 16u) dst_hi[l] |= static_cast<uint8_t>(1u << (2 * j + 1));
                }
            }
        }
        return out;
    };

    std::mt19937 rng(424242);
    const uint32_t N = 8, K = 512;
    // IQ4_XS: positive, negative, zero, constant-nibble, subnormal scales
    {
        const size_t nb = (size_t(N) * K) / 256u;
        std::vector<uint8_t> raw(nb * 136u);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + b * 136u;
            uint16_t d = uint16_t(rng() % 0x7000u);
            if (b == 0) d = 0x0000u;           // +0
            else if (b == 1) d = 0x8000u;      // -0
            else if (b == 2) d = 0x0001u;      // smallest subnormal
            else if (b == 3) d = 0xbc00u;      // -1.0
            else if (b == 4) d = 0x3c00u;      // +1.0
            std::memcpy(blk, &d, 2);
            for (size_t i = 2; i < 136u; ++i) blk[i] = uint8_t(rng() & 0xFFu);
            if (b == 4) {
                // Force sub-block 0 to constant nibble (range==0, vmin!=0) and sub-block 1 to ls==32 (dl==0)
                std::memset(blk + 8u, 0x77u, 16u);
                blk[4] = uint8_t((blk[4] & 0x0Fu) | (0x00u << 4));
                blk[2] = uint8_t((blk[2] & ~0x0Cu) | 0x08u); // ls = 32 -> dl = 0
            }
        }
        const auto f32 = dequantize_raw_to_f32(raw.data(), size_t(N) * K, GgmlType::IQ4_XS);
        const auto ref = ref_f32_to_w5(f32, N, K);
        const auto got = repack_iq4xs_to_dq2_w5_g32(raw.data(), N, K);
        ASSERT_TRUE(got.scale_zp == ref.scale_zp);
        ASSERT_TRUE(got.weights == ref.weights);
    }
    // IQ4_NL (K % 256 == 0)
    {
        const size_t nb = (size_t(N) * K) / 32u;
        std::vector<uint8_t> raw(nb * 18u);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + b * 18u;
            uint16_t d = uint16_t(rng() % 0x7000u);
            if (b == 0) d = 0x0000u;
            else if (b == 1) d = 0x0001u;
            else if (b == 2) d = 0xbc00u;
            std::memcpy(blk, &d, 2);
            for (size_t i = 2; i < 18u; ++i) blk[i] = uint8_t(rng() & 0xFFu);
            if (b == 3) std::memset(blk + 2u, 0xAAu, 16u);
        }
        const auto f32 = dequantize_raw_to_f32(raw.data(), size_t(N) * K, GgmlType::IQ4_NL);
        const auto ref = ref_f32_to_w5(f32, N, K);
        const auto got = repack_iq4nl_to_dq2_w5_g32(raw.data(), N, K);
        ASSERT_TRUE(got.scale_zp == ref.scale_zp);
        ASSERT_TRUE(got.weights == ref.weights);
    }
}

TEST_CASE(mapped_iq4_tiles_match_w5_planes_and_preserve_boundaries) {
    constexpr size_t blocks = 4096;
    std::mt19937 rng(526);
    for (const bool xs : {true, false}) {
        const auto pack = xs ? detail::pack_iq4_planes<GgmlType::IQ4_XS> : detail::pack_iq4_planes<GgmlType::IQ4_NL>;
        const size_t bytes = xs ? 136 : 144;
        std::vector<uint8_t> raw(blocks * bytes);
        for (auto& x : raw) x = uint8_t(rng());
        for (size_t i = 0; i < blocks; ++i) {
            auto* p = raw.data() + i * bytes;
            for (unsigned g = 0; g < (xs ? 1u : 8u); ++g) {
                const auto d = uint16_t((rng() & 0x8000) | (rng() % 0x7c00));
                std::memcpy(p + g * 18, &d, sizeof(d));
            }
            if (i % 17 == 0) std::memset(p + (xs ? 8 : 2), (i % 16) * 17, 16);
        }
        // Signed zero, the smallest subnormal and a rounding boundary
        // sensitive to contracting the wrong multiply-add on AArch64.
        raw[0] = 0;
        raw[1] = 0x80;
        raw[bytes] = 1;
        raw[bytes + 1] = 0;
        if (xs) {
            auto* p = raw.data() + bytes * 2;
            p[0] = 0x40;
            p[1] = 0x08;
            p[2] = 1;
            p[4] = 13; // signed multiplier -3
            std::memset(p + 8, 0xf1, 16);
            p[9] = 0xe4;
        }
        const auto ref = xs ? repack_iq4xs_to_dq2_w5_g32(raw.data(), blocks / 2, 512)
                            : repack_iq4nl_to_dq2_w5_g32(raw.data(), blocks / 2, 512);
        std::vector<uint8_t> lo(128 * blocks + 2, 0xcd), hi(32 * blocks + 2, 0xab), q(32 * blocks + 2, 0xef);
        for (size_t first = 0; first < blocks; first += 38) {
            const auto count = std::min<size_t>(38, blocks - first);
            ASSERT_TRUE(pack(raw.data() + first * bytes, count, lo.data() + 1 + first * 128,
                             hi.data() + 1 + first * 32, q.data() + 1 + first * 32));
        }
        ASSERT_EQ(std::memcmp(lo.data() + 1, ref.weights.data(), 128 * blocks), 0);
        ASSERT_EQ(std::memcmp(hi.data() + 1, ref.weights.data() + 128 * blocks, 32 * blocks), 0);
        ASSERT_EQ(std::memcmp(q.data() + 1, ref.scale_zp.data(), 32 * blocks), 0);
        ASSERT_TRUE(lo.front() == 0xcd && lo.back() == 0xcd);
        ASSERT_TRUE(hi.front() == 0xab && hi.back() == 0xab);
        ASSERT_TRUE(q.front() == 0xef && q.back() == 0xef);
        raw[bytes + 1] = 0x7c;
        ASSERT_TRUE(!pack(raw.data(), 2, lo.data(), hi.data(), q.data()));
    }
}

TEST_CASE(lookup_rows_sorted_large_table_matches_unsorted) {
    detail::WorkerPool workers;
    std::mt19937 rng(777);
    constexpr uint32_t width = 128, rows = 257;
    size_t elems, bytes;
    ggml_type_block_info(GgmlType::IQ4_NL, elems, bytes);
    const size_t stride = width / elems * bytes;
    std::vector<uint8_t> table(rows * stride);
    for (size_t i = 0; i < table.size(); ++i) table[i] = uint8_t(rng() & 0xFFu);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < width / elems; ++b) {
            uint16_t h = uint16_t(0x3800u + (rng() % 0x0800u));
            std::memcpy(table.data() + r * stride + b * bytes, &h, 2);
        }
    }
    for (uint32_t len : {1u, 2u, 16u, 32u, 128u, 513u}) {
        std::vector<int32_t> ids(len);
        for (uint32_t i = 0; i < len; ++i) {
            ids[i] = (i % 7 == 0) ? -1 : ((i % 7 == 1) ? int32_t(rows) : int32_t(rng() % rows));
        }
        std::vector<uint16_t> ref(size_t(len) * width, 0x5555);
        std::vector<uint16_t> got_reuse(size_t(len) * width, 0xAAAA);
        std::vector<uint16_t> got_noreuse(size_t(len) * width, 0xBBBB);
        detail::gather_embedding_rows(workers, table.data(), rows, stride, GgmlType::IQ4_NL,
                                      ids.data(), len, width, 0.25f, ref.data(), true, SIZE_MAX);
        detail::gather_embedding_rows(workers, table.data(), rows, stride, GgmlType::IQ4_NL,
                                      ids.data(), len, width, 0.25f, got_reuse.data(), true, 0u);
        detail::gather_embedding_rows(workers, table.data(), rows, stride, GgmlType::IQ4_NL,
                                      ids.data(), len, width, 0.25f, got_noreuse.data(), false, 0u);
        ASSERT_TRUE(got_reuse == ref);
        ASSERT_TRUE(got_noreuse == ref);
    }
}

TEST_CASE(test_mxfp4_repack_and_dequant_exact) {
    // 4 rows x 128 cols = 16 MXFP4 blocks (17 bytes each: 1B e8m0 + 16B qs)
    const uint32_t N = 4, K = 128;
    const size_t n_blocks = (static_cast<size_t>(N) * K) / 32u;
    std::vector<uint8_t> raw(n_blocks * 17u, 0);

    // Exhaustively cover all 16 E2M1 nibble values and edge E8M0 exponents
    const uint8_t test_exps[16] = {0, 1, 2, 10, 64, 120, 125, 126, 127, 128, 129, 130, 135, 140, 150, 200};
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* blk = raw.data() + b * 17u;
        blk[0] = test_exps[b % 16u];
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = static_cast<uint8_t>((j + b) & 0x0Fu);
            uint8_t hi = static_cast<uint8_t>((15 - j + b) & 0x0Fu);
            blk[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    auto ref = dequantize_raw_to_f32(raw.data(), N * K, GgmlType::MXFP4);
    auto packed = repack_mxfp4_to_dq2_w4_g32(raw.data(), N, K);
    ASSERT_EQ(packed.weight_bits, 4u);
    ASSERT_EQ(packed.group_size, 32u);
    ASSERT_EQ(packed.sym_zp_bf16, kSymZpMxfp4);
    ASSERT_TRUE(is_mxfp4_weight(packed.weight_bits, packed.sym_zp_bf16));
    ASSERT_EQ(packed.weights.size(), static_cast<size_t>(N) * (K / 2u));
    ASSERT_EQ(packed.scale_bf16.size(), static_cast<size_t>(N) * (K / 32u));
    ASSERT_TRUE(packed.scale_zp.empty());

    auto sim = simulate_dq2_to_f32(packed);
    ASSERT_EQ(sim.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        // Every E8M0 power-of-2 * integer in [-12..12] is exactly representable in BF16 (<= 4 mantissa bits)
        // except extreme subnormal e8m0 <= 1 where BF16 flushes to 0.
        if (std::fabs(ref[i]) > 1e-37f) {
            ASSERT_NEAR(sim[i], ref[i], std::fabs(ref[i]) * 1e-6f);
        } else {
            ASSERT_NEAR(sim[i], ref[i], 1e-36f);
        }
    }

    GgufTensorInfo info;
    info.name = "mxfp4_test";
    info.type = GgmlType::MXFP4;
    info.ndim = 2;
    info.shape = {N, K};
    info.data = raw.data();
    info.nbytes = raw.size();
    auto par = repack_tensor_to_dq2_parallel(info, 2);
    ASSERT_EQ(par.sym_zp_bf16, kSymZpMxfp4);
    ASSERT_TRUE(par.weights == packed.weights);
    ASSERT_TRUE(par.scale_bf16 == packed.scale_bf16);
}

TEST_CASE(test_pure_topology_gdn_and_mrope_metadata_fallbacks) {
    struct SyntheticSpec {
        std::string arch;
        uint32_t head_dim = 256;
        uint32_t rotary_dim = 64;
        uint32_t full_attention_interval = 4;
        uint32_t ssm_inner_size = 0; // 0 => omit KV
        bool emit_mrope = false;
        uint32_t mrope[3] = {0, 0, 0};
        struct TensorSpec {
            std::string name;
            std::vector<uint64_t> gguf_dims; // innermost first
        };
        std::vector<TensorSpec> tensors;
    };

    auto build_gguf = [](const SyntheticSpec& spec) {
        std::vector<uint8_t> buf;
        push_bytes(buf, "GGUF", 4);
        push_pod<uint32_t>(buf, 3); // version 3
        push_pod<uint64_t>(buf, spec.tensors.size());

        uint64_t n_kv = 4; // architecture, block_count, key_length, rope.dimension_count
        if (spec.full_attention_interval > 0) ++n_kv;
        if (spec.ssm_inner_size > 0) ++n_kv;
        if (spec.emit_mrope) ++n_kv;
        push_pod<uint64_t>(buf, n_kv);

        const std::string pfx = spec.arch + ".";
        push_gguf_str(buf, "general.architecture"); push_pod<uint32_t>(buf, 8); push_gguf_str(buf, spec.arch);
        push_gguf_str(buf, pfx + "block_count"); push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, 4);
        push_gguf_str(buf, pfx + "attention.key_length"); push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, spec.head_dim);
        push_gguf_str(buf, pfx + "rope.dimension_count"); push_pod<uint32_t>(buf, 4); push_pod<uint32_t>(buf, spec.rotary_dim);
        if (spec.full_attention_interval > 0) {
            push_gguf_str(buf, pfx + "full_attention_interval");
            push_pod<uint32_t>(buf, 4);
            push_pod<uint32_t>(buf, spec.full_attention_interval);
        }
        if (spec.ssm_inner_size > 0) {
            push_gguf_str(buf, pfx + "ssm.inner_size");
            push_pod<uint32_t>(buf, 4);
            push_pod<uint32_t>(buf, spec.ssm_inner_size);
        }
        if (spec.emit_mrope) {
            push_gguf_str(buf, pfx + "rope.dimension_sections");
            push_pod<uint32_t>(buf, 9); // Array
            push_pod<uint32_t>(buf, 4); // U32
            push_pod<uint64_t>(buf, 3);
            push_pod<uint32_t>(buf, spec.mrope[0]);
            push_pod<uint32_t>(buf, spec.mrope[1]);
            push_pod<uint32_t>(buf, spec.mrope[2]);
        }

        uint64_t offset = 0;
        for (const auto& t : spec.tensors) {
            push_gguf_str(buf, t.name);
            push_pod<uint32_t>(buf, static_cast<uint32_t>(t.gguf_dims.size()));
            uint64_t numel = 1;
            for (uint64_t d : t.gguf_dims) {
                push_pod<uint64_t>(buf, d);
                numel *= d;
            }
            push_pod<uint32_t>(buf, static_cast<uint32_t>(GgmlType::F32));
            push_pod<uint64_t>(buf, offset);
            offset = align_up_sz(static_cast<size_t>(offset + numel * sizeof(float)), 32);
        }

        buf.resize(align_up_sz(buf.size(), 32) + static_cast<size_t>(offset), 0);
        return buf;
    };

    // Case 1: ssm.inner_size > 0 + explicit rope.dimension_sections -> preserve explicit sections
    {
        SyntheticSpec spec;
        spec.arch = "custom_hybrid_explicit";
        spec.rotary_dim = 64;
        spec.ssm_inner_size = 4096;
        spec.emit_mrope = true;
        spec.mrope[0] = 16;
        spec.mrope[1] = 8;
        spec.mrope[2] = 8;
        GgufFile gf;
        std::string err;
        ASSERT_TRUE(gf.open_memory(build_gguf(spec), &err));
        const auto& mc = gf.model_config();
        ASSERT_TRUE(mc.has_gdn_hybrid());
        ASSERT_TRUE(mc.prefer_wy_prefill_chunk(true));
        ASSERT_TRUE(!mc.prefer_wy_prefill_chunk(false));
        ASSERT_TRUE(mc.has_mrope());
        ASSERT_EQ(mc.mrope_section[0], 16u);
        ASSERT_EQ(mc.mrope_section[1], 8u);
        ASSERT_EQ(mc.mrope_section[2], 8u);
        ASSERT_TRUE(mc.mrope_interleaved);
        ASSERT_TRUE(mc.is_gdn_layer(0));
        ASSERT_TRUE(!mc.is_gdn_layer(3));
    }

    // Case 2: ssm.inner_size > 0 + missing rope.dimension_sections (rotary_dim=64) -> backfill [11, 11, 10]
    {
        SyntheticSpec spec;
        spec.arch = "custom_hybrid_nomrope";
        spec.rotary_dim = 64;
        spec.ssm_inner_size = 4096;
        GgufFile gf;
        std::string err;
        ASSERT_TRUE(gf.open_memory(build_gguf(spec), &err));
        const auto& mc = gf.model_config();
        ASSERT_TRUE(mc.has_gdn_hybrid());
        ASSERT_TRUE(mc.prefer_wy_prefill_chunk(true));
        ASSERT_TRUE(mc.has_mrope());
        ASSERT_EQ(mc.mrope_section[0], 11u);
        ASSERT_EQ(mc.mrope_section[1], 11u);
        ASSERT_EQ(mc.mrope_section[2], 10u);
        ASSERT_TRUE(mc.mrope_interleaved);
    }

    // Case 2b: ssm.inner_size > 0 + missing rope.dimension_sections (rotary_dim=128 != 64) -> no [11,11,10] backfill
    {
        SyntheticSpec spec;
        spec.arch = "custom_hybrid_rot128";
        spec.head_dim = 128;
        spec.rotary_dim = 128;
        spec.ssm_inner_size = 4096;
        GgufFile gf;
        std::string err;
        ASSERT_TRUE(gf.open_memory(build_gguf(spec), &err));
        const auto& mc = gf.model_config();
        ASSERT_TRUE(mc.has_gdn_hybrid());
        ASSERT_TRUE(mc.prefer_wy_prefill_chunk(true));
        ASSERT_TRUE(!mc.has_mrope());
        ASSERT_TRUE(!mc.mrope_interleaved);
    }

    // Case 3: Missing ssm.inner_size KV, arbitrary non-"qwen35" arch, but GDN tensors present
    for (const char* tensor_name : {"blk.0.ssm_a", "blk.0.ssm_conv1d.weight", "blk.0.ssm_out.weight"}) {
        SyntheticSpec spec;
        spec.arch = "arbitrary_vendor_hybrid";
        spec.rotary_dim = 64;
        spec.ssm_inner_size = 0; // Omit KV!
        if (std::strcmp(tensor_name, "blk.0.ssm_out.weight") == 0) {
            spec.tensors.push_back({tensor_name, {4096, 16}}); // gguf_dims [in=4096, out=16]
        } else if (std::strcmp(tensor_name, "blk.0.ssm_conv1d.weight") == 0) {
            spec.tensors.push_back({tensor_name, {4, 16}});
        } else {
            spec.tensors.push_back({tensor_name, {32}});
        }
        GgufFile gf;
        std::string err;
        ASSERT_TRUE(gf.open_memory(build_gguf(spec), &err));
        const auto& mc = gf.model_config();
        ASSERT_TRUE(mc.has_gdn_tensors);
        ASSERT_TRUE(mc.has_gdn_hybrid());
        ASSERT_TRUE(mc.prefer_wy_prefill_chunk(true));
        ASSERT_TRUE(mc.is_gdn_layer(0));
        ASSERT_TRUE(!mc.is_gdn_layer(3));
        ASSERT_TRUE(mc.has_mrope());
        ASSERT_EQ(mc.mrope_section[0], 11u);
        ASSERT_EQ(mc.mrope_section[1], 11u);
        ASSERT_EQ(mc.mrope_section[2], 10u);
        ASSERT_TRUE(mc.mrope_interleaved);
        if (std::strcmp(tensor_name, "blk.0.ssm_out.weight") == 0) {
            ASSERT_EQ(mc.ssm_inner_size, 4096u);
        }
    }

    // Case 4: Pure standard Transformer (no SSM KV, no GDN tensors) -> NEVER misclassified regardless of arch string!
    for (const char* arch_name : {"llama", "qwen3", "qwen35", "totally_custom_transformer"}) {
        SyntheticSpec spec;
        spec.arch = arch_name;
        spec.head_dim = 128;
        spec.rotary_dim = 64; // Even with rotary_dim==64!
        spec.full_attention_interval = 0;
        spec.ssm_inner_size = 0;
        spec.tensors.push_back({"blk.0.attn_q.weight", {16, 16}});
        GgufFile gf;
        std::string err;
        ASSERT_TRUE(gf.open_memory(build_gguf(spec), &err));
        const auto& mc = gf.model_config();
        ASSERT_TRUE(!mc.has_gdn_tensors);
        ASSERT_TRUE(!mc.has_gdn_hybrid());
        ASSERT_TRUE(!mc.prefer_wy_prefill_chunk(true));
        ASSERT_TRUE(!mc.has_mrope());
        ASSERT_EQ(mc.mrope_section[0], 0u);
        ASSERT_EQ(mc.mrope_section[1], 0u);
        ASSERT_EQ(mc.mrope_section[2], 0u);
        ASSERT_TRUE(!mc.mrope_interleaved);
    }
}

TEST_CASE(test_q5_0_and_q5_1_all_w5_layouts) {
    // Cover Full256 (K=256), Half128 (K=384), and Block32 (K=64, 352, 704) for Q5_0 & Q5_1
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

    const uint32_t N = 16u;
    for (uint32_t K : {64u, 128u, 256u, 352u, 384u, 704u}) {
        const size_t nb = static_cast<size_t>(N) * (K / 32u);
        // Q5_0: 22B/block
        std::vector<uint8_t> raw50(nb * 22u, 0);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = raw50.data() + b * 22u;
            const float d = (b % 7 == 0) ? 0.0f : (0.01f + 0.003f * static_cast<float>((b * 11) % 19));
            const uint16_t dh = to_f16(d);
            std::memcpy(blk, &dh, 2);
            const uint32_t qh = static_cast<uint32_t>(0xA53C91E7u ^ (b * 0x9e3779b9u));
            std::memcpy(blk + 2, &qh, 4);
            for (int j = 0; j < 16; ++j) {
                blk[6 + j] = static_cast<uint8_t>(((b * 7 + j * 13) & 0xFFu));
            }
        }
        auto ref50 = dequantize_raw_to_f32(raw50.data(), static_cast<size_t>(N) * K, GgmlType::Q5_0);
        std::vector<uint16_t> bf50(ref50.size(), 0);
        dequantize_raw_to_bf16(raw50.data(), ref50.size(), GgmlType::Q5_0, bf50.data(), 1.0f);
        for (size_t i = 0; i < ref50.size(); ++i) {
            ASSERT_NEAR(bf16_to_f32(bf50[i]), ref50[i], std::fabs(ref50[i]) * 1e-2f + 1e-5f);
        }
        for (bool sym2b : {false, true}) {
            auto pk = repack_q5_0_to_dq2_w5_g32(raw50.data(), N, K, sym2b);
            ASSERT_EQ(pk.weight_bits, 5u);
            ASSERT_EQ(pk.sym_zp_bf16, sym2b ? kSymZpQ5_0 : uint16_t(0u));
            auto sim = simulate_dq2_to_f32(pk);
            ASSERT_EQ(sim.size(), ref50.size());
            for (size_t i = 0; i < ref50.size(); ++i) {
                ASSERT_NEAR(sim[i], ref50[i], std::fabs(ref50[i]) * 1e-2f + 1e-5f);
            }
        }
        GgufTensorInfo info50;
        info50.name = "q5_0_test";
        info50.type = GgmlType::Q5_0;
        info50.ndim = 2;
        info50.shape = {N, K};
        info50.data = raw50.data();
        info50.nbytes = raw50.size();
        RepackOptions opts;
        opts.compact_sym_scale = true;
        auto p_seq = repack_tensor_to_dq2(info50, opts);
        auto p_par = repack_tensor_to_dq2_parallel(info50, 2, opts);
        ASSERT_EQ(p_par.sym_zp_bf16, kSymZpQ5_0);
        ASSERT_TRUE(p_par.weights == p_seq.weights);
        ASSERT_TRUE(p_par.scale_bf16 == p_seq.scale_bf16);

        // Q5_1: 24B/block (including d==0 && m!=0 and d==0 && m==0 edge cases!)
        std::vector<uint8_t> raw51(nb * 24u, 0);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = raw51.data() + b * 24u;
            const float d = (b == 0 || b == 1) ? 0.0f : (0.015f + 0.002f * static_cast<float>((b * 5) % 17));
            const float m = (b == 0) ? -0.25f : ((b == 1) ? 0.0f : (-0.1f + 0.02f * static_cast<float>(b % 9)));
            const uint16_t dh = to_f16(d);
            const uint16_t mh = to_f16(m);
            std::memcpy(blk, &dh, 2);
            std::memcpy(blk + 2, &mh, 2);
            const uint32_t qh = static_cast<uint32_t>(0x5C3A19F0u ^ (b * 0x85ebca6bu));
            std::memcpy(blk + 4, &qh, 4);
            for (int j = 0; j < 16; ++j) {
                blk[8 + j] = static_cast<uint8_t>(((b * 11 + j * 17) & 0xFFu));
            }
        }
        auto ref51 = dequantize_raw_to_f32(raw51.data(), static_cast<size_t>(N) * K, GgmlType::Q5_1);
        auto pk51 = repack_q5_1_to_dq2_w5_g32(raw51.data(), N, K);
        ASSERT_EQ(pk51.weight_bits, 5u);
        ASSERT_EQ(pk51.sym_zp_bf16, uint16_t(0u));
        auto sim51 = simulate_dq2_to_f32(pk51);
        ASSERT_EQ(sim51.size(), ref51.size());
        for (size_t i = 0; i < ref51.size(); ++i) {
            ASSERT_NEAR(sim51[i], ref51[i], std::fabs(ref51[i]) * 2e-2f + 2e-3f);
        }
    }
}

int main() {
    return test_fw::run_all("test_gguf");
}
