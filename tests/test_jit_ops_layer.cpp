#include "cv84x6/cpu_ref.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/runtime.hpp"
#include "../src/layer_bindings.hpp"
#include "../src/attention_plan.hpp"
#include "../src/recurrent_move.hpp"
#include "../src/pointwise.hpp"
#include "test_framework.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

using namespace cv84x6;

TEST_CASE(exp_range_reduction_and_terminal_gate_keep_fp32_sources) {
    CoreCmdStream st;
    emit_lmem_fp32_exp(st, 7, 127, 0, 1024, 2048, 3072, 4096);
    detail::multiply_to_bf16(st, 7, 127, 5120, 1024, 6144);
    const auto count = st.bdc_cmd_count();
    ASSERT_TRUE(count >= 6u);
    ASSERT_EQ(st.bdc_size(), count * ArDesc::kSize);
    auto field = [&](size_t i, size_t bit, size_t width) {
        return read_bits(st.bdc_data() + i * ArDesc::kSize, ArDesc::kSize, bit, width);
    };
    ASSERT_EQ(field(0, 45, 5), uint32_t(ArEuType::Clamp));
    ASSERT_EQ(field(0, 51, 2), 3u);
    ASSERT_EQ(field(0, 224, 32), 0xc2ae0000u); // -87
    ASSERT_EQ(field(0, 256, 32), 0x42ae0000u);
    ASSERT_EQ(field(4, 45, 5), uint32_t(ArEuType::Mac));
    ASSERT_EQ(field(4, 160, 32), 2048u); // Accumulate into the clamped input.
    ASSERT_EQ(field(4, 224, 32), 0xbf317218u);
    ASSERT_EQ(field(count - 1, 45, 5), uint32_t(ArEuType::FuseMulCast));
    ASSERT_EQ(field(count - 1, 64, 3), uint32_t(TiuPrec::Bf16));
    ASSERT_EQ(field(count - 1, 67, 3), uint32_t(TiuPrec::Fp32));
    ASSERT_EQ(field(count - 1, 70, 3), uint32_t(TiuPrec::Fp32));
}

TEST_CASE(recurrent_plans_distinguish_stream_counts_and_eight_replay_slots) {
    using detail::recurrent_plan_key;
    const auto single = recurrent_plan_key(1, 0, 0, false, nullptr);
    const auto batch = recurrent_plan_key(8, 0, 0, false, nullptr);
    ASSERT_TRUE(single != batch);
    ASSERT_TRUE(batch != recurrent_plan_key(8, 8, 0, false, nullptr));
    uint32_t counts[8]{};
    for (uint32_t i = 0; i < 4; ++i) {
        counts[i] = 3;
        auto first = recurrent_plan_key(8, 8, 4, true, counts);
        counts[i] = 0;
        counts[i + 4] = 3;
        ASSERT_TRUE(first != recurrent_plan_key(8, 8, 4, true, counts));
        counts[i + 4] = 0;
    }
    ASSERT_EQ(recurrent_plan_key(8, 0, 3, true, counts), recurrent_plan_key(8, 0, 3, true, nullptr));
}

TEST_CASE(archive_attention_rows_include_partial_lane_and_empty_groups) {
    constexpr uint32_t rows = 2112;
    std::vector<uint32_t> src(rows), indices(rows);
    for (uint32_t j = 0; j < rows; ++j) src[j] = j * 11 + 3;
    for (uint32_t count : {0u, 1u, 17u, 63u, 2048u, 2055u, rows}) {
        detail::stripe_kv_rows(src.data(), count, rows, 65536, indices.data());
        for (uint32_t j = 0; j < rows; ++j)
            ASSERT_EQ(indices[(j % kNpuNum) * (rows / kNpuNum) + j / kNpuNum],
                      j < count ? src[j] : 65536u);
    }
    for (uint32_t bad : {rows - 1, rows + 1}) {
        bool rejected = false;
        try {
            detail::stripe_kv_rows(src.data(), rows, bad, 0, indices.data());
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        ASSERT_TRUE(rejected);
    }
}

TEST_CASE(layer_bindings_match_independent_descriptor_rewrites) {
    for (uint32_t width : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer original(width, 4 - width);
        for (uint32_t c = 0; c < width; ++c) {
            auto& st = original.core(c);
            DmaTensorDesc d;
            d.src_addr = make_tagged_addr(5 + c, 0x123450u);
            d.dst_addr = make_tagged_addr(22 + c, 0x9abcu);
            st.emit_dma_tensor(d, PatchRole::Weight, PatchRole::None, kSlotQProj);
            st.emit_dma_tensor(d, PatchRole::ScaleZp, PatchRole::None, kSlotQProj);
            st.emit_dma_tensor(d, PatchRole::KvCacheK, PatchRole::None, kSlotKvKRead);
            st.emit_dma_tensor(d, PatchRole::None, PatchRole::KvCacheV, kSlotKvVWrite);
            st.emit_dma_tensor(d, PatchRole::Input, PatchRole::None, kSlotQProj);
            st.emit_dma_tensor(d, PatchRole::Custom, PatchRole::None, kSlotGdnSpgb + 1);
            st.emit_dma_tensor(d, PatchRole::Weight, PatchRole::None, kSlotGdnConvW);
        }
        original.finalize();
        LayerWeightOffsets w;
        w.q_w = 0x100001000ULL;
        w.q_q = 0x300008000ULL;
        auto bindings = detail::LayerBindings::attention(w, 0x20000, 0x40000);
        bindings.set(PatchRole::Weight, 16, 0x50000, kSlotGdnConvW);
        auto expected = original;
        expected.patch_addresses(PatchRole::Weight, kTagLayerWeights, w.q_w, kSlotQProj);
        expected.patch_addresses(PatchRole::ScaleZp, kTagLayerWeights, w.q_q, kSlotQProj);
        expected.patch_addresses(PatchRole::KvCacheK, kKeepExistingTag, 0x20000, kSlotKvKRead);
        expected.patch_addresses(PatchRole::KvCacheV, kKeepExistingTag, 0x40000, kSlotKvVWrite);
        expected.patch_addresses(PatchRole::Weight, 16, 0x50000, kSlotGdnConvW);
        for (uint32_t c = 0; c < width; ++c) {
            const auto& src = original.core(c);
            auto bytes = src.gdma_bytes();
            ASSERT_EQ(bindings.apply(src, bytes.data()), 5u);
            ASSERT_TRUE(bytes == expected.core(c).gdma_bytes());
            ASSERT_EQ(bindings.apply(src, bytes.data()), 5u);
            ASSERT_TRUE(bytes == expected.core(c).gdma_bytes());
            ASSERT_TRUE(bytes != src.gdma_bytes());
        }
    }
}

TEST_CASE(recurrent_image_keys_include_state_weights_scales_and_tags) {
    LayerWeightOffsets w;
    const auto a = detail::LayerBindings::recurrent(w, 10, 20);
    ASSERT_TRUE(a == detail::LayerBindings::recurrent(w, 10, 20));
    ASSERT_TRUE(!(a == detail::LayerBindings::recurrent(w, 11, 20)));
    ASSERT_TRUE(!(a == detail::LayerBindings::recurrent(w, 10, 21)));
    w.down_w = 1;
    ASSERT_TRUE(!(a == detail::LayerBindings::recurrent(w, 10, 20)));
    w.down_w = 0;
    w.down_q = 1;
    ASSERT_TRUE(!(a == detail::LayerBindings::recurrent(w, 10, 20)));
    auto b = a;
    b.set(PatchRole::Weight, 17, 0, kSlotGdnConvW);
    ASSERT_TRUE(!(a == b));
}

TEST_CASE(rebased_dense_images_preserve_active_offsets_and_ignore_unused_bias) {
    using Bindings = detail::LayerBindings;
    MultiCoreCmdBuffer program(2, 2);
    DmaTensorDesc desc;
    desc.src_addr = make_tagged_addr(kTagLayerWeights, 0x303u);
    desc.dst_addr = make_tagged_addr(kTagKvVWrite, 0x204u);
    program.core(0).emit_dma_tensor(desc, PatchRole::Weight, PatchRole::None, kSlotQProj);
    program.core(0).emit_dma_tensor(desc, PatchRole::ScaleZp, PatchRole::None, kSlotQProj);
    program.core(1).emit_dma_tensor(desc, PatchRole::None, PatchRole::KvCacheV, kSlotKvVWrite);
    desc.src_addr = make_tagged_addr(kTagKvKRead, 0x401u);
    program.core(1).emit_dma_tensor(desc, PatchRole::KvCacheK, PatchRole::None, kSlotKvKRead);
    desc.src_addr = make_tagged_addr(kTagGdnSpgb, 0x80u);
    program.core(1).emit_dma_tensor(desc, PatchRole::Custom, PatchRole::None, kSlotGdnSpgb);
    program.finalize();
    const auto used = Bindings::usage(program);
    auto make = [](uint64_t origin) {
        LayerWeightOffsets w;
        w.q_w = origin + 33;
        w.q_q = origin + 0x100000104ULL;
        auto b = Bindings::attention(w, origin + 0x704u, origin + 0x829u);
        b.set(PatchRole::Custom, kTagGdnSpgb, origin + 0x223u, kSlotGdnSpgb);
        return b;
    };
    for (const uint64_t origin : {0ULL, 0xffffffc0ULL, 0x200000000ULL}) {
        // A tag binding is 256-byte aligned even if the minimum live
        // tensor starts partway into the page or straddles 4 GiB.
        auto canonical = make(origin & 255);
        canonical.rebase(used);
        auto b = make(origin);
        const auto bases = b.rebase(used);
        ASSERT_TRUE(b == canonical);
        ASSERT_EQ(bases[kTagLayerWeights], (origin + 33) & ~uint64_t(255));
        ASSERT_EQ(bases[kTagKvKRead], (origin + 0x704) & ~uint64_t(255));
        ASSERT_EQ(bases[kTagKvVWrite], (origin + 0x829) & ~uint64_t(255));
        ASSERT_EQ(bases[kTagGdnSpgb], (origin + 0x223) & ~uint64_t(255));
        ASSERT_EQ(bases[kTagKvKWrite], 0u);
        auto full = program, relative = program;
        ASSERT_EQ(make(origin).apply(full), 5u);
        ASSERT_EQ(b.apply(relative), 5u);
        for (uint32_t c = 0; c < program.num_cores(); ++c) {
            for (const auto& s : program.core(c).patch_slots()) {
                auto read = [&](const MultiCoreCmdBuffer& buf) {
                    const auto bit = s.is_dst ? DmaTensorDesc::kDstAddrBitOffset : DmaTensorDesc::kSrcAddrBitOffset;
                    uint64_t data;
                    std::memcpy(&data, buf.core(c).gdma_data() + s.gdma_byte_offset + bit / 8, sizeof(data));
                    return data & kAddrMask45;
                };
                ASSERT_EQ(read(full), read(relative) + bases[extract_tag(read(relative))]);
            }
        }
        b = make(origin);
        b.set(PatchRole::ScaleZp, kTagLayerWeights, origin + 0x100000108ULL, kSlotQProj);
        b.rebase(used);
        ASSERT_TRUE(!(b == canonical));
    }
}

TEST_CASE(dense_stream_rebase_preserves_multiplexed_kv_tags_and_layer_offsets) {
    using Bindings = detail::LayerBindings;
    MultiCoreCmdBuffer cmd(2, 2);
    for (uint32_t s = 0; s < 2; ++s) {
        DmaTensorDesc d;
        d.src_addr = make_tagged_addr(5 + s, s * 512);
        d.dst_addr = make_tagged_addr(22 + s, 128 + s * 512);
        auto& core = cmd.core(s);
        core.emit_dma_tensor(d, PatchRole::KvCacheK, PatchRole::None, kSlotKvKRead);
        core.emit_dma_tensor(d, PatchRole::KvCacheV, PatchRole::None, kSlotKvVRead);
        core.emit_dma_tensor(d, PatchRole::None, PatchRole::KvCacheK, kSlotKvKWrite);
        core.emit_dma_tensor(d, PatchRole::None, PatchRole::KvCacheV, kSlotKvVWrite);
    }
    cmd.finalize();
    const auto used = Bindings::usage(cmd);
    auto original = Bindings::attention({}, 0x100000080ULL, 0x180000040ULL);
    auto relative = original;
    const auto bases = relative.rebase(used, true);
    for (uint32_t tag = 0; tag < bases.size(); ++tag) {
        const bool active = tag == 5 || tag == 6 || tag == 22 || tag == 23;
        ASSERT_EQ(bases[tag], active ? 0x100000000ULL : 0ULL);
    }
    auto expected = cmd;
    ASSERT_EQ(Bindings::attention({}, 0x80, 0x80000040).apply(expected), 8u);
    ASSERT_EQ(relative.apply(cmd), 8u);
    for (uint32_t c = 0; c < 2; ++c)
        ASSERT_EQ(std::memcmp(expected.core(c).gdma_data(), cmd.core(c).gdma_data(), cmd.core(c).gdma_size()), 0);
    auto adjacent = Bindings::attention({}, 0x100001080ULL, 0x180001040ULL);
    adjacent.rebase(used, true);
    ASSERT_TRUE(relative == adjacent);
    auto shifted_v = Bindings::attention({}, 0x100001080ULL, 0x180001080ULL);
    shifted_v.rebase(used, true);
    ASSERT_TRUE(!(relative == shifted_v));
}

TEST_CASE(test_noncontiguous_kv_write_ranges) {
    const int64_t cells[] = {0, 1, 2, 509, 510, 8, 511};
    auto runs = detail::kv_write_runs(7, [&](uint32_t i) { return cells[i]; });
    ASSERT_EQ(runs.size(), 4u);
    uint32_t row = 0;
    for (auto run : runs) {
        ASSERT_EQ(run.tok_start, row);
        for (uint32_t i = 0; i < run.tok_len; ++i) {
            ASSERT_TRUE(row < 7);
            ASSERT_EQ(run.cell_offset + i, static_cast<uint64_t>(cells[row]));
            ++row;
        }
    }
    ASSERT_EQ(row, 7u);
    GqaAttentionConfig a;
    a.M = 7;
    a.max_seq = a.kv_bucket = 512;
    a.kv_write_runs = runs;
    MultiCoreCmdBuffer cmd;
    emit_gqa_attention_4core(cmd, a);
    for (const auto& bad : {KvWriteRun{3, 509, 2}, KvWriteRun{2, 2, 511}, KvWriteRun{0, 1, UINT64_MAX}}) {
        a.kv_write_runs = {bad};
        bool rejected = false;
        try {
            emit_gqa_attention_4core(cmd, a);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        ASSERT_TRUE(rejected);
    }
}

TEST_CASE(test_decode_rows_require_disjoint_writes_and_literal_masks) {
    int32_t contiguous[] = {0, 1, 2, -1};
    ASSERT_TRUE(!detail::displaced_slice(contiguous, 4));
    ASSERT_TRUE(!detail::displaced_slice(contiguous, 3));
    ASSERT_TRUE(!detail::displaced_slice(contiguous + 3, 1));
    ASSERT_TRUE(detail::displaced_slice(contiguous + 1, 3));
    contiguous[2] = 7;
    ASSERT_TRUE(detail::displaced_slice(contiguous, 4));
    constexpr uint16_t off = 0xfc00u;
    int64_t dst[] = {4, 3};
    uint16_t mask[] = {0, off, 0, off, 0, off, 0, 0, off, 0, off, off};
    const auto make = [&] { return detail::DecodeRows::make(2, 8, dst, mask, 6); };
    auto plan = make();
    ASSERT_EQ(plan.rows, 2u);
    ASSERT_EQ(plan.longest, 3u);
    uint32_t ids[64]{};
    float out[64]{};
    plan.fill(out, 32, ids);
    uint32_t expected[] = {0, 2, 4, 0, 1, 3};
    for (size_t i = 0; i < 64; ++i) {
        const size_t row = i / 32, col = i % 32;
        ASSERT_EQ(ids[row * 32 + (col % 16) * 2 + col / 16],
                  expected[row * 3 + (col < 3 ? col : 0)]);
        ASSERT_TRUE(out[i] == (col < 3 ? 0.0f : -1e9f));
    }
    int32_t rows[] = {0, -1, 2, -1, 4, -1, 0, 1, -1, 3, -1, -1};
    auto mapped = [&] { return detail::DecodeRows::make(2, 8, dst, mask, 6, rows, 2); };
    ASSERT_TRUE(mapped().cells == plan.cells);
    rows[4] = 2;
    ASSERT_EQ(mapped().rows, 0u);
    rows[4] = 8;
    ASSERT_EQ(mapped().rows, 0u);
    mask[3] = 0;
    ASSERT_EQ(make().rows, 0u); // one row can see the other's write
    mask[3] = off;
    mask[5] = 0x8001u;
    ASSERT_EQ(make().rows, 0u); // preserve even subnormal bias
    mask[5] = off;
    dst[0] = 6;
    ASSERT_EQ(make().rows, 0u);
    dst[0] = -1;
    ASSERT_EQ(make().rows, 0u);
    dst[0] = 4;
    ASSERT_EQ(detail::DecodeRows::make(2, 4, dst, mask, 6).rows, 0u);
    ASSERT_EQ(detail::DecodeRows::make(2, 8, dst, nullptr, 6).rows, 0u);
}

TEST_CASE(test_unified_kv_dense_permutation_after_slot_reuse) {
    detail::KvPositions pos;
    ASSERT_TRUE(!pos.update(16, {0, 1}, {0, 1}));
    ASSERT_TRUE(pos.update(16, {2, 3}, {0, 1}));
    ASSERT_TRUE(pos.update(16, {0, 1}, {2, 3}));
    const int64_t dst[] = {4};
    const uint16_t mask[] = {0, 0, 0, 0, 0};
    const int32_t cells[] = {0, 1, 2, 3, 4};
    ASSERT_TRUE(!detail::displaced_slice(cells, 5));
    // The latest append is in order but the prefix still needs gathering.
    ASSERT_TRUE(pos.update(16, {4}, {4}));
    auto plan = detail::DecodeRows::make(1, 16, dst, mask, 5, cells, 1);
    plan.chronological(pos.at);
    ASSERT_TRUE(plan.cells == std::vector<uint32_t>({2, 3, 0, 1, 4}));
    ASSERT_TRUE(!pos.update(16, {0, 1, 2, 3}, {0, 1, 2, 3}));
    ASSERT_TRUE(pos.update(16, {1}, {3}));
    ASSERT_TRUE(!pos.update(8, {2}, {2}));
    ASSERT_EQ(pos.at[1], -1);
    pos.clear();
    ASSERT_TRUE(pos.at.empty());
    ASSERT_EQ(pos.shifted, 0u);
}

TEST_CASE(test_unified_kv_holes_keep_logical_order_and_mask) {
    constexpr uint16_t z = 0xfc00u;
    const int32_t map[] = {2, 3, 7, 8, 0, 1, 9, -1};
    const uint16_t mask[] = {0, z, 0, 0, 0, 0, 0, 0,
                             0, z, 0, z, 0, 0, 0, z};
    const std::vector<uint32_t> toks{0, 1, 2, 3};
    auto make = [&] { return detail::PrefillRows::make(2, 4, 16, toks, map, mask, 4); };
    auto p = make();
    ASSERT_EQ(p.view.rows, 2u);
    // The first request appended two tokens in lower cells. The second
    // contains a repeated temporal coordinate and keeps physical order.
    std::vector<int32_t> pos{1, 2, 2, 3, -1, -1, -1, 0, 1, 1};
    p.view.chronological(pos, &p.columns);
    ASSERT_TRUE(p.view.cells == std::vector<uint32_t>({7, 8, 2, 3, 0, 1, 9}));
    ASSERT_TRUE(p.columns == std::vector<uint32_t>({2, 3, 0, 1, 0, 1, 2}));
    float weights[256]{};
    uint32_t indices[128]{};
    p.fill(toks, mask, weights, 64, indices);
    ASSERT_EQ(indices[0], 7u);
    ASSERT_EQ(indices[12], 3u);
    for (size_t r = 0; r < 4; ++r) {
        for (size_t c = 0; c < 64; ++c) {
            const bool visible = r < 2 ? c < 3 + r : (c < 3 && (c != 1 || r == 3));
            ASSERT_TRUE(weights[r * 64 + c] == (visible ? 0.f : -1e9f));
        }
    }
    auto original = make();
    for (int32_t v : {-1, 2, 4, 100}) {
        auto q = original;
        pos[3] = v;
        q.view.chronological(pos, &q.columns);
        ASSERT_TRUE(q.view.cells == original.view.cells);
        ASSERT_TRUE(q.columns == original.columns);
    }
    pos.resize(2);
    auto q = original;
    q.view.chronological(pos);
    ASSERT_TRUE(q.view.cells == original.view.cells);
}

TEST_CASE(test_unified_kv_chunk_keeps_stream_columns_and_masks) {
    constexpr uint16_t z = 0xfc00u;
    int32_t map[] = {3, 4, 10, -1, 2, 6, 9, 15};
    uint16_t mask[] = {0, z, z, z, 0, 0, z, z, 0, 0, 0, z,
                       0, 0, z, z, 0, 0, 0, z, 0, 0, 0, 0};
    std::vector<uint32_t> toks{0, 1, 3, 4};
    auto make = [&] { return detail::PrefillRows::make(2, 6, 16, toks, map, mask, 4); };
    const auto rows = make();
    ASSERT_EQ(rows.view.rows, 2u);
    ASSERT_EQ(rows.view.longest, 3u);
    ASSERT_TRUE(rows.view.cells == std::vector<uint32_t>({3, 4, 2, 6, 9}));
    float weights[256]{};
    uint32_t indices[128]{};
    rows.fill(toks, mask, weights, 64, indices);
    ASSERT_EQ(indices[0], 3u);
    ASSERT_EQ(indices[4], 4u);
    ASSERT_EQ(indices[64], 2u);
    ASSERT_EQ(indices[72], 9u);
    for (size_t r = 0; r < 4; ++r) {
        for (size_t c = 0; c < 64; ++c) {
            const auto active = c < 4 && !mask[toks[r] * 4 + c];
            ASSERT_TRUE(weights[r * 64 + c] == (active ? 0.f : -1e9f));
        }
    }
    map[7] = 16;
    ASSERT_EQ(make().view.rows, 0u);
    map[7] = 15;
    mask[0] = 0x3c00u;
    ASSERT_EQ(make().view.rows, 0u);
    mask[0] = 0;
    toks[1] = 3;
    ASSERT_EQ(make().view.rows, 0u);
}

TEST_CASE(test_mixed_prefill_shared_slice_requires_isolated_writes) {
    // Two old slots resume as two fresh two-token prompts enter.
    const int64_t writes[] = {4, 5, 6, 7, 8, 9};
    int32_t map[] = {0, 1, 4, 5, 6, 7, 8, 9, -1};
    std::vector<uint16_t> mask(6 * 9, 0xfc00u);
    for (uint32_t i = 0; i < 6; ++i) mask[i * 9 + i + 2] = 0;
    mask[0] = mask[10] = mask[3 * 9 + 4] = mask[5 * 9 + 6] = 0;
    const auto group = [&] {
        return detail::independent_prefill(6, 4, writes, map, mask.data(), 9, 64);
    };
    const auto parts = group();
    ASSERT_EQ(parts.size(), 2u);
    ASSERT_EQ(parts[0].rows, 2u);
    ASSERT_EQ(parts[0].streams, 2u);
    ASSERT_EQ(parts[1].rows, 4u);
    ASSERT_EQ(parts[1].streams, 2u);
    const auto packed = detail::PrefillRows::make(2, 6, 64, {2, 3, 4, 5}, map, mask.data(), 9, true);
    ASSERT_EQ(packed.view.rows, 2u);
    ASSERT_EQ(packed.view.longest, 2u);
    ASSERT_TRUE(packed.view.cells == std::vector<uint32_t>({6, 7, 8, 9}));
    mask[2 * 9 + 2] = 0;
    ASSERT_TRUE(group().empty());  // cross-request dependency
    mask[2 * 9 + 2] = 0xfc00u;
    mask[5 * 9 + 6] = 0x3c00u;
    ASSERT_TRUE(group().empty());  // additive bias
    mask[5 * 9 + 6] = 0;
    map[4] = 5;
    ASSERT_TRUE(group().empty());  // repeated cell
}

TEST_CASE(test_plain_prefill_slices_survive_flat_chunk_boundaries) {
    ASSERT_EQ(detail::prefill_streams(0, 0), 1u);
    ASSERT_EQ(detail::prefill_streams(0, 9), 1u);
    ASSERT_EQ(detail::prefill_streams(4, 1), 4u);
    ASSERT_EQ(detail::prefill_streams(1, 8), 1u);
    ASSERT_EQ(detail::prefill_time_cap(8, false, 16384), 256u);
    ASSERT_EQ(detail::prefill_time_cap(8, false, 16385), 64u);
    ASSERT_EQ(detail::prefill_time_cap(8, true, 128), 64u);
    ASSERT_EQ(detail::prefill_time_cap(5, true, 4096), 102u);
    for (uint32_t batch : {5u, 6u, 7u, 8u}) {
        const auto streams = detail::prefill_streams(0, batch);
        ASSERT_EQ(streams, batch);
        constexpr uint32_t width = 64;
        std::vector<int32_t> map;
        std::vector<uint32_t> tokens;
        std::vector<uint16_t> mask;
        for (uint32_t i = 0; i < width * batch; ++i) {
            map.push_back(i);
            tokens.push_back(i);
            for (uint32_t j = 0; j < width; ++j)
                mask.push_back(j <= i % width ? 0 : 0xfc00u);
        }
        const auto make = [&] {
            return detail::PrefillRows::make(streams, width * batch, width * batch,
                tokens, map.data(), mask.data(), width);
        };
        const auto whole = make();
        ASSERT_EQ(whole.view.rows, batch);
        ASSERT_EQ(whole.view.longest, width);
        tokens.resize(256);
        ASSERT_EQ(make().view.rows, 0u);
    }
}

TEST_CASE(test_compact_prefill_checks_each_stream_including_padding_and_late_bias) {
    constexpr uint32_t width = 128, n = 9;
    std::vector<uint32_t> tokens;
    std::vector<int32_t> map;
    std::vector<uint16_t> mask;
    for (uint32_t s = 0; s < 2; ++s) {
        for (uint32_t j = 0; j < width; ++j)
            map.push_back(j >= width - 3u || (s && j == 7u) ? -1 : int32_t(2 * j + s));
        for (uint32_t i = 0; i < n; ++i) {
            tokens.push_back(s * n + i);
            for (uint32_t j = 0; j < width; ++j) {
                const bool visible = j <= 100 + i && (!s || j != 24);
                mask.push_back(map[s * width + j] == -1 ? 0x7e00u : visible ? 0 : 0xfc00u);
            }
        }
    }
    const auto plan = [&] {
        return detail::PrefillRows::make(2, n * 2, width * 2, tokens, map.data(), mask.data(), width);
    };
    auto p = plan();
    ASSERT_EQ(p.view.rows, 2u);
    ASSERT_EQ(p.view.offsets[1], 109u);
    ASSERT_EQ(p.view.offsets[2], 216u);
    std::vector<float> out(2 * n * width);
    std::vector<uint32_t> idx(2 * width);
    for (unsigned trial = 0; trial < 2; ++trial) {
        if (trial) {
            std::swap(p.columns[23], p.columns[104]);
            std::swap(p.view.cells[23], p.view.cells[104]);
        }
        p.fill(tokens, mask.data(), out.data(), width, idx.data());
        for (uint32_t t = 0; t < n * 2; ++t) {
            const auto start = p.view.offsets[t / n];
            const auto count = p.view.offsets[t / n + 1] - start;
            for (uint32_t j = 0; j < width; ++j) {
                const bool show = j < count && !mask[t * width + p.columns[start + j]];
                ASSERT_TRUE(out[t * width + j] == (show ? 0.f : -1e9f));
            }
        }
    }
    // A column can be visible in one row but carry a bias in a later row.
    mask[(n * 2 - 1) * width + 12] = 0x8000u;
    ASSERT_EQ(plan().view.rows, 0u);
}

TEST_CASE(test_kv_mask_matches_scalar_for_every_half_value) {
    constexpr uint32_t n = 65536;
    std::vector<uint16_t> mask(n);
    std::vector<int32_t> map(n);
    std::vector<float> expected(n), actual(n);
    const int64_t write = 15;
    for (unsigned mode : {0u, 1u, 2u}) {
        uint32_t last = uint32_t(write);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t cell = mode == 2 ? (i * 3203u) % n : i;
            map[i] = int32_t(cell);
            mask[i] = uint16_t(i);
            const float f = f16_to_f32(mask[i]);
            expected[cell] = std::isfinite(f) ? std::max(f, -1e9f) : -1e9f;
            if (f > -1e4f) last = std::max(last, cell);
        }
        detail::AttentionMask view(&write, mask.data(), mode ? map.data() : nullptr, n, n, 1, 1);
        ASSERT_EQ(view.last(1, [](size_t) { return 0u; }), last);
        ASSERT_TRUE(!view.simple_decode(15, 15));
        view.fill(0, n, actual.data());
        ASSERT_TRUE(std::memcmp(expected.data(), actual.data(), n * sizeof(float)) == 0);
    }
}

TEST_CASE(test_kv_mask_respects_padding_scatter_and_subsets) {
    constexpr uint16_t z = 0xfc00u;
    const int64_t writes[] = {1, 2, 17, 18};
    const int32_t map[] = {0, 1, 2, -1, 5, 1, -1, 6};
    uint16_t mask[] = {0, 0, z, 0, 0, 0, 0, 0,
                       z, 0, 0, 0x8000u, 0, 0x3c00u, z, z};
    detail::AttentionMask first(writes, mask, map, 16, 4, 2, 1);
    ASSERT_TRUE(first.simple_decode(1, 1));
    ASSERT_TRUE(!first.simple_decode(1, 0));
    ASSERT_TRUE(!first.simple_decode(3, 3));
    ASSERT_EQ(first.last(2, [](size_t j) { return 1u - j; }), 2u);
    float out[8]{};
    first.fill(1, 8, out);
    for (int i = 0; i < 8; ++i) ASSERT_EQ(out[i], i < 3 ? 0.f : -1e9f);
    detail::AttentionMask split(writes, mask, map, 16, 4, 4, 2);
    ASSERT_EQ(split.last(1, [](size_t) { return 3u; }), 5u);
    ASSERT_EQ(split.last(1, [](size_t) { return 2u; }), 6u);
    split.fill(2, 8, out);
    ASSERT_TRUE(std::signbit(out[6]) && out[6] == 0.f);
    ASSERT_EQ(out[1], 0.f);
    ASSERT_EQ(out[5], -1e9f);
    split.fill(3, 8, out);
    ASSERT_EQ(out[1], 1.f);
    ASSERT_EQ(out[5], 0.f);
    ASSERT_EQ(out[6], -1e9f);
    detail::AttentionMask implicit(writes, nullptr, nullptr, 16, 0, 4, 1);
    implicit.fill(3, 8, out);
    for (int i = 0; i < 8; ++i) ASSERT_EQ(out[i], i < 3 ? 0.f : -1e9f);
}

TEST_CASE(test_causal_suffix_requires_an_exact_mask) {
    std::vector<uint16_t> mask(6 * 10, 0xfc00);
    for (uint32_t r = 0; r < 6; ++r) {
        for (uint32_t c = 0; c <= 2 + r; ++c) mask[r * 10 + c] = 0;
    }
    ASSERT_TRUE(detail::causal_suffix(6, 2, 8, mask.data(), 10));
    ASSERT_TRUE(detail::causal_suffix(6, 2, 8, nullptr, 0));
    ASSERT_TRUE(!detail::causal_suffix(6, 0, 8, mask.data(), 10));
    ASSERT_TRUE(!detail::causal_suffix(6, 2, 8, mask.data(), 7));
    ASSERT_TRUE(!detail::causal_suffix(6, 0, 4, nullptr, 0));
    mask[3] = 0;
    ASSERT_TRUE(!detail::causal_suffix(6, 2, 8, mask.data(), 10));
    mask[3] = 0xfc00;
    mask[54] = 0xbc00;
    ASSERT_TRUE(!detail::causal_suffix(6, 2, 8, mask.data(), 10));

    GqaAttentionConfig a;
    a.M = 512;
    a.kv_bucket = a.max_seq = 1024;
    a.n_heads = a.n_kv_heads = 4;
    MultiCoreCmdBuffer full, causal;
    emit_gqa_attention_4core(full, a);
    a.causal_suffix = true;
    emit_gqa_attention_4core(causal, a);
    for (uint32_t c = 0; c < 4; ++c) {
        ASSERT_TRUE(causal.core(c).gdma_cmd_count() < full.core(c).gdma_cmd_count());
        ASSERT_TRUE(causal.core(c).bdc_cmd_count() < full.core(c).bdc_cmd_count());
    }
}

TEST_CASE(test_only_exact_aligned_causal_masks_are_compact) {
    const auto full = plan_rope_mask_layout(512, 128, 32768);
    const auto slim = plan_rope_mask_layout(512, 128, 32768, true);
    ASSERT_TRUE(!full.diagonal_mask && slim.diagonal_mask);
    ASSERT_EQ(slim.mask_off, full.mask_off);
    ASSERT_EQ(slim.total_bytes, slim.mask_off + 256u * 256u * 4u);
    ASSERT_TRUE(!plan_rope_mask_layout(384, 128, 1024, true).diagonal_mask);
    ASSERT_TRUE(!plan_rope_mask_layout(512, 128, 1088, true).diagonal_mask);
    ASSERT_TRUE(!plan_rope_mask_layout(512, 128, 256, true).diagonal_mask);
    std::vector<float> mask(256 * 256 + 1, 7.f);
    detail::fill_diagonal_mask(mask.data());
    ASSERT_EQ(mask.back(), 7.f);
    for (uint32_t i = 0; i < 256; ++i) {
        for (uint32_t j = 0; j < 256; ++j) {
            ASSERT_EQ(mask[256 * i + j], j > i ? -1e9f : 0.f);
        }
    }
    GqaAttentionConfig a;
    a.M = 512;
    a.kv_bucket = a.max_seq = 1024;
    a.n_heads = a.n_kv_heads = 4;
    a.diagonal_mask = true;
    MultiCoreCmdBuffer cmd;
    bool rejected = false;
    try {
        emit_gqa_attention_4core(cmd, a);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    ASSERT_TRUE(rejected);
    a.causal_suffix = true;
    emit_gqa_attention_4core(cmd, a);
}

TEST_CASE(test_gqa_partial_kv_tile) {
    for (uint32_t m : {1u, 8u}) {
        uint32_t full = 0, extra = 0;
        for (uint32_t rows : {2048u, 2112u, 2176u, 2240u, 2304u}) {
            MultiCoreCmdBuffer cmd(1);
            GqaAttentionConfig a;
            a.prefill_head_tile = 1; // Count transfers per head.
            a.M = m;
            a.kv_bucket = a.max_seq = rows;
            a.n_heads = 16;
            a.n_kv_heads = 2;
            a.head_dim = 256;
            a.skip_kv_write = true;
            emit_gqa_attention_4core(cmd, a);
            const auto n = cmd.core(0).gdma_cmd_count();
            if (rows == 2048u) full = n;
            else if (rows == 2112u) {
                // One more K, V and mask transfer for each attention sweep.
                extra = n - full;
                ASSERT_EQ(extra, 3u * (m == 1u ? a.n_kv_heads : a.n_heads));
            } else {
                ASSERT_EQ(n, full + extra);
            }
        }
    }
}

TEST_CASE(short_gqa_uses_one_kv_sweep_per_head_tile) {
    for (uint32_t cores : {1u, 2u, 4u}) {
        for (uint32_t tokens : {2u, 3u, 5u, 8u, 16u, 17u, 31u, 32u}) {
            GqaAttentionConfig a;
            a.M = tokens;
            a.n_heads = 16;
            a.n_kv_heads = 2;
            a.head_dim = 256;
            a.skip_kv_write = true;
            a.attn_output_gate = true;
            a.emit_end_barrier = false;
            auto transfers = [&](uint32_t rows, uint32_t heads) {
                a.prefill_head_tile = heads;
                a.kv_bucket = a.max_seq = rows;
                MultiCoreCmdBuffer cmd(cores, 4 - cores);
                ASSERT_TRUE(emit_gqa_attention_4core(cmd, a) <= kLaneSize);
                uint32_t total = 0;
                for (uint32_t i = 0; i < cores; ++i) {
                    ASSERT_TRUE(cmd.core(i).gdma_cmd_count() > 0u);
                    total += cmd.core(i).gdma_cmd_count();
                }
                return total;
            };
            const auto packed = transfers(2112u, 8u);
            ASSERT_TRUE(packed < transfers(2112u, 1u));
            if (tokens == 8u) {
                // Tail consumes two KV commands and two mask broadcasts
                // (8 lanes each), per reader of a physical KV head.
                ASSERT_EQ(packed - transfers(2048u, 8u), 4u * std::max(2u, cores));
            }
        }
    }
}

TEST_CASE(test_read_only_gqa_splits_query_heads) {
    for (uint32_t heads : {6u, 16u}) {
        MultiCoreCmdBuffer cmd(4);
        GqaAttentionConfig a;
        a.prefill_head_tile = 1; // Isolate the sharding schedule.
        a.M = 8;
        a.kv_bucket = a.max_seq = 2112;
        a.n_heads = heads;
        a.n_kv_heads = 2;
        a.head_dim = 256;
        a.skip_kv_write = true;
        a.emit_end_barrier = false;
        a.has_qk_norm = false;
        emit_gqa_attention_4core(cmd, a);
        uint32_t total = 0;
        for (uint32_t c = 0; c < 4; ++c) {
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
            total += cmd.core(c).gdma_cmd_count();
        }
        MultiCoreCmdBuffer serial(1);
        emit_gqa_attention_4core(serial, a);
        ASSERT_EQ(total, serial.core(0).gdma_cmd_count());
    }
}

TEST_CASE(test_gqa_decode_shares_work_by_stream) {
    for (uint32_t cores : {2u, 4u}) {
        for (uint32_t count : {2u, 3u, 4u, 8u}) {
            GqaAttentionConfig a;
            a.M = a.n_streams = count;
            a.kv_bucket = a.max_seq = 576;
            a.n_heads = 8;
            a.n_kv_heads = cores / 2;
            a.has_qk_norm = false;
            a.emit_end_barrier = false;
            ASSERT_TRUE(!a.can_shard_streams(cores));
            a.per_token_kv_write = true;
            for (uint32_t i = 0; i < count; ++i) a.kv_write_tags[i] = 11 + i;
            ASSERT_TRUE(a.can_shard_streams(cores));
            MultiCoreCmdBuffer reference(cores, 4 - cores), split(cores, 4 - cores);
            emit_gqa_attention_4core(reference, a);
            a.kv_ready_msg_id = 0x19;
            emit_gqa_attention_4core(split, a);
            for (uint32_t k = 0; k < a.n_kv_heads; ++k) {
                const auto& even = split.core(2 * k);
                const auto& odd = split.core(2 * k + 1);
                ASSERT_TRUE(even.gdma_cmd_count() > 2 && odd.gdma_cmd_count() > 2);
                // Disjoint streams including RoPE. Both cores add one fence.
                ASSERT_EQ(even.gdma_cmd_count() + odd.gdma_cmd_count(),
                          reference.core(k).gdma_cmd_count() + 4);
                ASSERT_EQ(even.bdc_cmd_count() + odd.bdc_cmd_count(),
                          reference.core(k).bdc_cmd_count() + 4);
            }
            a.kv_write_runs = {{0, count, 0}};
            ASSERT_TRUE(!a.can_shard_streams(cores));
        }
    }
}

TEST_CASE(test_gqa_one_writer_per_sharded_head) {
    for (uint32_t cores : {2u, 4u}) {
        for (uint32_t kv : {1u, 2u}) {
            GqaAttentionConfig a;
            a.prefill_head_tile = 1; // Same work per reader before folding.
            a.M = 18;
            a.n_streams = 2;
            a.kv_bucket = a.max_seq = 320;
            a.n_heads = 6;
            a.n_kv_heads = kv;
            a.head_dim = 128;
            a.has_qk_norm = false;
            a.emit_end_barrier = false;
            a.kv_ready_msg_id = 0x19;
            a.kv_write_runs = {{0, 9, 4}, {9, 9, 21}};
            const bool split = kv < cores;
            ASSERT_EQ(a.can_shard_queries(cores), split);
            MultiCoreCmdBuffer parallel(cores, 4 - cores);
            MultiCoreCmdBuffer serial(1);
            emit_gqa_attention_4core(parallel, a);
            emit_gqa_attention_4core(serial, a);
            uint32_t bdc = 0, gdma = 0;
            for (uint32_t c = 0; c < cores; ++c) {
                ASSERT_TRUE(parallel.core(c).gdma_cmd_count() > 2);
                bdc += parallel.core(c).bdc_cmd_count();
                gdma += parallel.core(c).gdma_cmd_count();
            }
            // The same Q and KV work, plus one send/wait pair per engine.
            const uint32_t fence = split ? cores * 2u : 0;
            ASSERT_EQ(gdma, serial.core(0).gdma_cmd_count() + fence);
            ASSERT_EQ(bdc, serial.core(0).bdc_cmd_count() + fence);
            a.kv_write_only = true;
            ASSERT_TRUE(!a.can_shard_queries(cores));
            a.kv_write_only = false;
            a.M = a.n_streams;
            ASSERT_TRUE(!a.can_shard_queries(cores));
        }
    }
}

TEST_CASE(test_rmsnorm_swiglu_resadd_4core) {
    for (uint32_t M : {1u, 17u, 64u}) {
        MultiCoreCmdBuffer cmd;
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = 1024;
        rn.patch_slot_id = 1;
        uint32_t lmem_rn = emit_rmsnorm_4core(cmd, rn);
        ASSERT_TRUE(lmem_rn <= kLaneSize);

        SwiGluConfig sg;
        sg.M = M;
        sg.ffn_size = 3072;
        uint32_t lmem_sg = emit_swiglu_4core(cmd, sg);
        ASSERT_TRUE(lmem_sg <= kLaneSize);

        ResidualAddConfig add;
        add.M = M;
        add.hidden = 1024;
        uint32_t lmem_add = emit_residual_add_4core(cmd, add);
        ASSERT_TRUE(lmem_add <= kLaneSize);

        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0u);
            ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
            ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
        }
        // RMSNorm weight slot must be recorded in PatchTable
        size_t w_slots = 0;
        for (const auto& s : cmd.patch_table()) {
            if (s.role == PatchRole::Weight && s.slot_id == 1) w_slots++;
        }
        ASSERT_TRUE(w_slots >= ((M == 1u) ? 1u : 4u));
    }
}

TEST_CASE(test_gqa_flash_attention_decode_and_prefill) {
    const std::pair<uint32_t, uint32_t> shapes[] = {
        {1u, 64u}, {1u, 128u}, {1u, 512u}, {1u, 2048u},
        {17u, 64u}, {64u, 64u}, {64u, 256u}, {64u, 512u},
    };
    for (auto [M, kv_bucket] : shapes) {
        MultiCoreCmdBuffer cmd;
        GqaAttentionConfig attn;
        attn.M = M;
        attn.kv_bucket = kv_bucket;
        attn.max_seq = 2048;
        attn.n_heads = 16;
        attn.n_kv_heads = 8;
        attn.head_dim = 128;
        attn.has_qk_norm = true;
        attn.slot_q_norm_w = kSlotQNormW;
        attn.slot_k_norm_w = kSlotKNormW;
        attn.slot_kv_k_read = kSlotKvKRead;
        attn.slot_kv_v_read = kSlotKvVRead;
        attn.slot_kv_k_write = kSlotKvKWrite;
        attn.slot_kv_v_write = kSlotKvVWrite;

        uint32_t lmem = emit_gqa_attention_4core(cmd, attn);
        ASSERT_TRUE(lmem <= kLaneSize);
        cmd.finalize();

        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 10u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
            ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
            ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
        }
    }
}

TEST_CASE(prefill_flash_shares_scratch_without_retiling_kv) {
    for (uint32_t cores : {1u, 2u, 4u}) {
        for (uint32_t width : {128u, 256u}) {
            for (bool causal : {false, true}) {
                GqaAttentionConfig cfg;
                cfg.M = 513;       // final Q row must run independently
                cfg.head_dim = width;
                cfg.n_heads = 4;
                cfg.n_kv_heads = 2;
                cfg.max_seq = 2048;
                cfg.kv_bucket = 1088; // four full blocks and a 64-column tail
                cfg.attn_output_gate = width == 256;
                cfg.rotary_dim = cfg.attn_output_gate ? 64 : width;
                cfg.causal_suffix = causal;
                cfg.kv_ready_msg_id = 0x1b;
                MultiCoreCmdBuffer compact(cores), original(cores);
                ASSERT_TRUE(emit_gqa_attention_4core(compact, cfg) <= kLaneSize);
                cfg.prefill_query_tile = 64;
                ASSERT_TRUE(emit_gqa_attention_4core(original, cfg) <= kLaneSize);
                for (uint32_t c = 0; c < cores; ++c) {
                    ASSERT_TRUE(compact.core(c).gdma_cmd_count() < original.core(c).gdma_cmd_count());
                    ASSERT_TRUE(compact.core(c).bdc_cmd_count() < original.core(c).bdc_cmd_count());
                }
            }
        }
    }
}

TEST_CASE(test_rope_and_causal_mask_buffer) {
    const uint32_t M = 4, D = 128, kv = 64;
    auto layout = plan_rope_mask_layout(M, D, kv);
    std::vector<uint8_t> buf;
    fill_rope_and_mask_buffer(buf, layout, /*start_pos=*/10, M, D, kv, 1000000.0f);
    ASSERT_EQ(buf.size(), static_cast<size_t>(layout.total_bytes));

    const auto* cos_p = reinterpret_cast<const float*>(buf.data() + layout.cos_off);
    const auto* sin_p = reinterpret_cast<const float*>(buf.data() + layout.sin_off);
    const auto* mask_p = reinterpret_cast<const float*>(buf.data() + layout.mask_off);

    // Check trig identity cos^2 + sin^2 == 1 and exact freq_0 (pos=10 -> angle=10.0)
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t i = 0; i < D / 2; ++i) {
            float c = cos_p[m * (D / 2) + i];
            float s = sin_p[m * (D / 2) + i];
            ASSERT_NEAR(c * c + s * s, 1.0f, 1e-5f);
        }
        ASSERT_NEAR(cos_p[m * (D / 2) + 0], std::cos(static_cast<float>(10 + m)), 1e-5f);
        ASSERT_NEAR(sin_p[m * (D / 2) + 0], std::sin(static_cast<float>(10 + m)), 1e-5f);

        // Causal mask: k <= 10 + m -> 0.0f, k > 10 + m -> -1e9f
        for (uint32_t k = 0; k < kv; ++k) {
            float expected = (k <= 10u + m) ? 0.0f : -1e9f;
            ASSERT_EQ(mask_p[m * kv + k], expected);
        }
    }
}

TEST_CASE(test_28_layer_cmd_patching_and_multi_fullnet_payload) {
    auto neuron = plan_neuron_layout(64, 1024, 3072, 16, 8, 128);
    auto rm_dec = plan_rope_mask_layout(1, 128, 64);

    // Template A (Q6_K v/down) & Template B (Q4_K v/down)
    TransformerLayerConfig cfg;
    cfg.M = 1;
    cfg.kv_bucket = 64;
    cfg.max_seq = 2048;
    cfg.neuron = neuron;
    cfg.rope_mask = rm_dec;
    cfg.quant = LayerQuantSpec{4, 4, 8, 4, 4, 4, 8, 32};
    auto tmpl_q6 = jit_transformer_layer_4core(cfg);

    cfg.quant = LayerQuantSpec{4, 4, 4, 4, 4, 4, 4, 32};
    auto tmpl_q4 = jit_transformer_layer_4core(cfg);

    // Clone & patch across 28 layers and verify bit-exact rollback to 0!
    std::vector<MultiCoreCmdBuffer> layers;
    layers.reserve(28);
    for (uint32_t l = 0; l < 28; ++l) {
        bool is_q6 = (l % 2 == 0);
        auto cmd = is_q6 ? tmpl_q6 : tmpl_q4;
        LayerWeightOffsets w;
        uint64_t base = static_cast<uint64_t>(l + 1) * 0x1000000ULL;
        w.attn_norm_w = base + 0x100;
        w.q_w = base + 0x2000; w.q_q = base + 0x102000;
        w.k_w = base + 0x200000; w.k_q = base + 0x300000;
        w.v_w = base + 0x400000; w.v_q = base + 0x500000;
        w.q_norm_w = base + 0x600000;
        w.k_norm_w = base + 0x601000;
        w.o_w = base + 0x700000; w.o_q = base + 0x800000;
        w.ffn_norm_w = base + 0x900000;
        w.gate_w = base + 0xA00000; w.gate_q = base + 0xB00000;
        w.up_w = base + 0xC00000; w.up_q = base + 0xD00000;
        w.down_w = base + 0xE00000; w.down_q = base + 0xF00000;
        uint64_t kv_off = static_cast<uint64_t>(l) * 0x800000ULL;

        size_t patched = patch_layer_cmd_buffer(cmd, w, kv_off, kv_off);
        ASSERT_TRUE(patched > 150u);

        // Spot check patched addresses match expected offsets
        for (const auto& s : cmd.patch_table()) {
            uint64_t addr = cmd.read_patched_addr(s);
            if (s.slot_id == kSlotAttnNormW) {
                ASSERT_EQ(extract_tag(addr), kTagLayerWeights);
                ASSERT_EQ(extract_offset(addr), extract_offset(s.base_addr45) + w.attn_norm_w);
            } else if (s.slot_id == kSlotKvKWrite) {
                ASSERT_EQ(extract_tag(addr), kTagKvKWrite);
                ASSERT_EQ(extract_offset(addr), extract_offset(s.base_addr45) + kv_off);
            } else if (s.slot_id == kSlotDownProj && s.role == PatchRole::Weight) {
                ASSERT_EQ(extract_offset(addr), extract_offset(s.base_addr45) + w.down_w);
            }
        }

        // Verify rollback to 0 restores exact template GDMA bytes!
        if (l == 5) {
            MultiCoreCmdBuffer rollback = cmd;
            patch_layer_cmd_buffer(rollback, LayerWeightOffsets{}, 0, 0);
            const auto& orig = is_q6 ? tmpl_q6 : tmpl_q4;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(rollback.core(c).gdma_bytes() == orig.core(c).gdma_bytes());
            }
        }
        layers.push_back(std::move(cmd));
    }

    // Build output_norm + lm_head (vocab=151936, W8-g32)
    OutputHeadConfig hcfg;
    hcfg.vocab_size = 151936;
    hcfg.lm_head_bits = 8;
    hcfg.tag_input = 13;
    auto head_cmd = jit_output_head_4core(hcfg);

    // Pack all 29 cmd_groups (28 layers + output_head) into ONE MultiFullnetRequest!
    MultiFullnetRequest req;
    for (uint8_t t = 4; t <= 13; ++t) {
        if (t == 12) continue;
        req.inputs.push_back({0x100000000ULL + t * 0x1000000ULL, make_tagged_addr(t, 0), 4096});
    }
    req.outputs.push_back({0x200000000ULL, make_tagged_addr(12, 0), 151936 * 2});
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        for (uint32_t l = 0; l < 28; ++l) {
            req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(layers[l].core(c).bdc_cmd_count()),
                static_cast<int32_t>(layers[l].core(c).gdma_cmd_count()),
                static_cast<uint32_t>(layers[l].core(c).bdc_bytes().size()),
                static_cast<uint32_t>(layers[l].core(c).gdma_bytes().size()),
            });
        }
        req.cmd_groups[c].push_back(CmdGroupDesc{
            static_cast<int32_t>(head_cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(head_cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(head_cmd.core(c).bdc_bytes().size()),
            static_cast<uint32_t>(head_cmd.core(c).gdma_bytes().size()),
        });
    }

    auto payload = build_multi_fullnet_payload(req);
    ASSERT_TRUE(payload.size() > 2000u);
    ASSERT_TRUE(payload.size() <= kMaxMultiFullnetPayloadBytes);
}

TEST_CASE(test_parallel_repack_bit_exact_and_accuracy_helper) {
    // Check parallel repacker matches single-threaded bit-for-bit on real Qwen3 GGUF if available
    const char* env_path = std::getenv("CV84X6_TEST_GGUF_PATH");
    const std::string gguf_path = env_path ? std::string(env_path) : std::string();
    std::ifstream probe(gguf_path);
    if (probe.good()) {
        GgufFile f;
        ASSERT_TRUE(f.open(gguf_path));
        const auto* t = f.find_tensor("blk.0.ffn_down.weight");
        ASSERT_TRUE(t != nullptr);
        auto single = repack_tensor_to_dq2(*t);
        auto parallel = repack_tensor_to_dq2_parallel(*t, 4);
        ASSERT_EQ(single.weights.size(), parallel.weights.size());
        ASSERT_EQ(single.scale_zp.size(), parallel.scale_zp.size());
        ASSERT_TRUE(single.weights == parallel.weights);
        ASSERT_TRUE(single.scale_zp == parallel.scale_zp);

        auto emb = cpu_ref_embed_token(f, 0);
        ASSERT_EQ(emb.size(), static_cast<size_t>(f.model_config().hidden_size));
    }

    std::vector<float> a = {1.0f, -2.0f, 3.0f, 4.0f};
    std::vector<float> b = {1.0f, -2.0f, 3.0f, 4.0f};
    auto acc = compute_accuracy(a, b);
    ASSERT_NEAR(acc.cosine, 1.0, 1e-7);
    ASSERT_NEAR(acc.max_abs_err, 0.0f, 1e-7f);
    ASSERT_EQ(acc.nan_count, 0u);
    ASSERT_EQ(acc.inf_count, 0u);
}

TEST_CASE(gdn_history_aliases_projection_without_overwriting_the_next_sequence) {
    for (auto nc : {1u, 2u, 4u}) {
        for (auto d : {64u, 96u, 128u}) {
            constexpr unsigned m = 2 * 129, k = 8, v = 16;
            const unsigned channels = (2 * k + v) * d;
            const auto layout = plan_neuron_layout(m, 1024, 1536, 8, 4, 128, false, k, v, d);
            ASSERT_EQ(layout.gdn_conv_buf + 3ull * channels * 2, layout.gdn_qkv);
            ASSERT_EQ(layout.gdn_qkv % 4096, 0u);
            ASSERT_TRUE(layout.gdn_qkv + uint64_t(m) * channels * 2 <= layout.gdn_z);
            GdnCoreConfig cfg;
            cfg.M = m;
            cfg.n_seqs = 2;
            cfg.num_k_heads = k;
            cfg.num_v_heads = v;
            cfg.head_dim = d;
            cfg.offset_qkv = layout.gdn_qkv;
            cfg.offset_conv_buf = layout.gdn_conv_buf;
            cfg.conv_state_slot_stride = 4ull * channels * 4;
            cfg.rec_state_slot_stride = uint64_t(v) * d * d * 4;
            MultiCoreCmdBuffer aliased(nc, 4 - nc), separate(nc, 4 - nc);
            ASSERT_TRUE(emit_gdn_core_4core(aliased, cfg) <= kLaneSize);
            cfg.offset_conv_buf = layout.total_bytes;
            ASSERT_TRUE(emit_gdn_core_4core(separate, cfg) <= kLaneSize);
            for (unsigned c = 0; c < nc; ++c) {
                ASSERT_TRUE(aliased.core(c).gdma_cmd_count() <= separate.core(c).gdma_cmd_count());
                ASSERT_EQ(aliased.core(c).bdc_cmd_count(), separate.core(c).bdc_cmd_count());
            }
            // Legacy 4-tap path (CV84X6_NO_GDN_CONV_1PASS=1) still avoids staging copy when aliased.
            ::setenv("CV84X6_NO_GDN_CONV_1PASS", "1", 1);
            MultiCoreCmdBuffer aliased_leg(nc, 4 - nc), separate_leg(nc, 4 - nc);
            cfg.offset_conv_buf = layout.gdn_conv_buf;
            ASSERT_TRUE(emit_gdn_core_4core(aliased_leg, cfg) <= kLaneSize);
            cfg.offset_conv_buf = layout.total_bytes;
            ASSERT_TRUE(emit_gdn_core_4core(separate_leg, cfg) <= kLaneSize);
            ::unsetenv("CV84X6_NO_GDN_CONV_1PASS");
            for (unsigned c = 0; c < nc; ++c) {
                ASSERT_TRUE(aliased_leg.core(c).gdma_cmd_count() < separate_leg.core(c).gdma_cmd_count());
                ASSERT_EQ(aliased_leg.core(c).bdc_cmd_count(), separate_leg.core(c).bdc_cmd_count());
            }
        }
    }
}

TEST_CASE(test_qwen35_gdn_and_gated_fa_32layer_patch_and_single_launch) {
    // Verify Qwen3.5-4B hybrid 32-layer architecture:
    //   24 GDN layers (16 k-heads, 32 v-heads, d=128, conv_k=4, Q5_K qkv/out, Q8_0 a/b, Q4_K z)
    //   + 8 Gated FA layers (n_q=16, n_kv=4, head_dim=256, rotary_dim=64, attn_output_gate=true)
    //   + output_norm + lm_head (vocab=248,320) -> 33 cmd_groups in ONE MULTI_FULLNET (<= 8192B)!
    const uint32_t H = 2560, F = 9216, n_q = 16, n_kv = 4, D = 256, R = 64;
    auto neuron = plan_neuron_layout(64, H, F, n_q, n_kv, D, /*attn_output_gate=*/true, 16, 32, 128);
    ASSERT_TRUE(neuron.gdn_conv_buf > 0 && neuron.gdn_o_buf > 0);

    // 1. Test standalone GDN core M=1, M=37 (partial), M=64, M=256, M=512 (Chunkwise WY) LMEM budget & patch slots
    auto neuron512 = plan_neuron_layout(512, H, F, n_q, n_kv, D, /*attn_output_gate=*/true, 16, 32, 128);
    std::vector<uint8_t> wy_consts;
    fill_gdn_wy_constants(wy_consts, kGdnWyChunkSize);
    auto wy_lay = plan_gdn_wy_const_layout(kGdnWyChunkSize);
    ASSERT_EQ(wy_consts.size(), static_cast<size_t>(wy_lay.total_bytes));
    const auto* eye_f32 = reinterpret_cast<const float*>(wy_consts.data() + wy_lay.eye_off);
    ASSERT_NEAR(eye_f32[0], 1.0f, 1e-6f);
    ASSERT_NEAR(eye_f32[1], 0.0f, 1e-6f);
    ASSERT_NEAR(eye_f32[kGdnWyChunkSize + 1], 1.0f, 1e-6f);

    for (uint32_t M : {1u, 37u, 64u, 256u, 512u}) {
        MultiCoreCmdBuffer cmd;
        GdnCoreConfig gdn;
        gdn.M = M;
        gdn.num_k_heads = 16;
        gdn.num_v_heads = 32;
        gdn.head_dim = 128;
        gdn.conv_kernel = 4;
        gdn.use_chunkwise_wy = (M > 1u);
        gdn.offset_qkv = neuron512.gdn_qkv;
        gdn.offset_z = neuron512.gdn_z;
        gdn.offset_alpha = neuron512.gdn_alpha;
        gdn.offset_beta = neuron512.gdn_beta;
        gdn.offset_conv_buf = neuron512.gdn_conv_buf;
        gdn.offset_qkv_act = neuron512.gdn_qkv_act;
        gdn.offset_gb_buf = neuron512.gdn_gb_buf;
        gdn.offset_o_buf = neuron512.gdn_o_buf;
        gdn.offset_wy_const = neuron512.gdn_wy_const;
        gdn.offset_out = neuron512.attn_out;
        gdn.slot_conv_w = kSlotGdnConvW;
        gdn.slot_neg_a = kSlotGdnNegA;
        gdn.slot_dt_bias = kSlotGdnDtBias;
        gdn.slot_ssm_norm = kSlotGdnSsmNorm;
        gdn.slot_conv_state = kSlotGdnConvState;
        gdn.slot_rec_state = kSlotGdnRecState;

        uint32_t peak = emit_gdn_core_4core(cmd, gdn);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
        }
    }

    // 2. Test standalone Gated FA + Partial RoPE M=1 and M=64
    for (uint32_t M : {1u, 64u}) {
        MultiCoreCmdBuffer cmd;
        auto rm = plan_rope_mask_layout(M, R, 128);
        GqaAttentionConfig attn;
        attn.M = M;
        attn.kv_bucket = 128;
        attn.max_seq = 4096;
        attn.n_heads = n_q;
        attn.n_kv_heads = n_kv;
        attn.head_dim = D;
        attn.rotary_dim = R;
        attn.has_qk_norm = true;
        attn.attn_output_gate = true;
        attn.offset_q = neuron.q;
        attn.offset_k = neuron.k;
        attn.offset_v = neuron.v;
        attn.offset_out = neuron.attn_out;
        attn.offset_rope_cos = rm.cos_off;
        attn.offset_rope_sin = rm.sin_off;
        attn.offset_attn_mask = rm.mask_off;
        uint32_t peak = emit_gqa_attention_4core(cmd, attn);
        ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
        cmd.finalize();
    }

    // 3. Build 2 templates (GDN + Gated FA) for M=1, patch all 32 layers + output head -> 33 groups!
    auto rm1 = plan_rope_mask_layout(1, R, 64);
    TransformerLayerConfig gdn_cfg;
    gdn_cfg.M = 1; gdn_cfg.kv_bucket = 64; gdn_cfg.max_seq = 4096;
    gdn_cfg.hidden_size = H; gdn_cfg.ffn_size = F;
    gdn_cfg.n_heads = n_q; gdn_cfg.n_kv_heads = n_kv;
    gdn_cfg.head_dim = D; gdn_cfg.rotary_dim = R;
    gdn_cfg.is_gdn = true;
    gdn_cfg.gdn_num_k_heads = 16; gdn_cfg.gdn_num_v_heads = 32;
    gdn_cfg.gdn_head_dim = 128; gdn_cfg.gdn_conv_kernel = 4;
    gdn_cfg.quant.is_gdn = true;
    gdn_cfg.quant.qkv_bits = 8; gdn_cfg.quant.z_bits = 4;
    gdn_cfg.quant.alpha_bits = 8; gdn_cfg.quant.beta_bits = 8;
    gdn_cfg.quant.ssm_out_bits = 8; gdn_cfg.quant.down_bits = 8;
    gdn_cfg.neuron = neuron; gdn_cfg.rope_mask = rm1;

    TransformerLayerConfig fa_cfg = gdn_cfg;
    fa_cfg.is_gdn = false;
    fa_cfg.quant.is_gdn = false;
    fa_cfg.has_qk_norm = true;
    fa_cfg.attn_output_gate = true;
    fa_cfg.quant.v_bits = 8;

    auto tmpl_gdn = jit_transformer_layer_4core(gdn_cfg);
    auto tmpl_fa = jit_transformer_layer_4core(fa_cfg);

    std::vector<MultiCoreCmdBuffer> layers;
    layers.reserve(32);
    for (uint32_t l = 0; l < 32u; ++l) {
        bool is_gdn = ((l + 1u) % 4u != 0u);
        MultiCoreCmdBuffer cmd = is_gdn ? tmpl_gdn : tmpl_fa;
        LayerWeightOffsets w;
        uint64_t base = static_cast<uint64_t>(l + 1u) * 0x4000000ULL;
        w.attn_norm_w = base;
        w.qkv_w = base + 0x1000; w.qkv_q = base + 0x2000;
        w.z_w = base + 0x3000; w.z_q = base + 0x4000;
        w.alpha_w = base + 0x5000; w.alpha_q = base + 0x6000;
        w.beta_w = base + 0x7000; w.beta_q = base + 0x8000;
        w.conv_w = base + 0x9000; w.neg_a = base + 0xA000;
        w.dt_bias = base + 0xB000; w.ssm_norm_w = base + 0xC000;
        w.ssm_out_w = base + 0xD000; w.ssm_out_q = base + 0xE000;
        w.q_w = base + 0x1000; w.q_q = base + 0x2000;
        w.k_w = base + 0x3000; w.k_q = base + 0x4000;
        w.v_w = base + 0x5000; w.v_q = base + 0x6000;
        w.q_norm_w = base + 0x7000; w.k_norm_w = base + 0x8000;
        w.o_w = base + 0x9000; w.o_q = base + 0xA000;
        w.ffn_norm_w = base + 0xF000;
        w.gate_w = base + 0x10000; w.gate_q = base + 0x11000;
        w.up_w = base + 0x12000; w.up_q = base + 0x13000;
        w.down_w = base + 0x14000; w.down_q = base + 0x15000;

        size_t np = is_gdn
            ? patch_gdn_layer_cmd_buffer(cmd, w, l * 0x20000ULL, l * 0x200000ULL)
            : patch_layer_cmd_buffer(cmd, w, l * 0x800000ULL, l * 0x800000ULL);
        ASSERT_TRUE(np > 50u);

        // Verify rollback restores original template GDMA bytes bit-for-bit!
        if (l == 0 || l == 3) {
            MultiCoreCmdBuffer rb = cmd;
            if (is_gdn) patch_gdn_layer_cmd_buffer(rb, LayerWeightOffsets{}, 0, 0);
            else patch_layer_cmd_buffer(rb, LayerWeightOffsets{}, 0, 0);
            const auto& orig = is_gdn ? tmpl_gdn : tmpl_fa;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(rb.core(c).gdma_bytes() == orig.core(c).gdma_bytes());
            }
        }
        layers.push_back(std::move(cmd));
    }

    OutputHeadConfig hcfg;
    hcfg.hidden_size = H;
    hcfg.vocab_size = 248320;
    hcfg.lm_head_bits = 8;
    hcfg.tag_input = 13;
    auto head_cmd = jit_output_head_4core(hcfg);

    MultiFullnetRequest req;
    for (uint8_t t : {uint8_t(4), uint8_t(5), uint8_t(6), uint8_t(7), uint8_t(8),
                      uint8_t(9), uint8_t(10), uint8_t(11), uint8_t(13), uint8_t(14), uint8_t(15)}) {
        req.inputs.push_back({0x100000000ULL + t * 0x1000000ULL, make_tagged_addr(t, 0), 4096});
    }
    req.outputs.push_back({0x200000000ULL, make_tagged_addr(12, 0), 248320 * 2});
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        for (uint32_t l = 0; l < 32u; ++l) {
            req.cmd_groups[c].push_back(CmdGroupDesc{
                static_cast<int32_t>(layers[l].core(c).bdc_cmd_count()),
                static_cast<int32_t>(layers[l].core(c).gdma_cmd_count()),
                static_cast<uint32_t>(layers[l].core(c).bdc_bytes().size()),
                static_cast<uint32_t>(layers[l].core(c).gdma_bytes().size()),
            });
        }
        req.cmd_groups[c].push_back(CmdGroupDesc{
            static_cast<int32_t>(head_cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(head_cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(head_cmd.core(c).bdc_bytes().size()),
            static_cast<uint32_t>(head_cmd.core(c).gdma_bytes().size()),
        });
    }
    auto payload = build_multi_fullnet_payload(req);
    ASSERT_TRUE(payload.size() > 3000u);
    ASSERT_TRUE(payload.size() <= kMaxMultiFullnetPayloadBytes);
}

TEST_CASE(test_recurrent_moves_snapshot_cycles_before_updating_zero_and_tail) {
    const int32_t src[] = {0, 1, 5, 2, 3, 4};
    const detail::RecurrentMove ring(8, -1, 0, src, 6);
    ASSERT_EQ(ring.sources.size(), 4u);
    ASSERT_EQ(ring.sources.front(), 5u);
    ASSERT_EQ(ring.writes.front().row, 2u);
    ASSERT_EQ(ring.writes.back().row, 5u);
    const int32_t dup[] = {1, 3, 1, 3};
    const detail::RecurrentMove copy(8, 3, 4, dup, 4);
    ASSERT_EQ(copy.sources.size(), 1u);
    ASSERT_EQ(copy.writes.size(), 5u);
    ASSERT_EQ(copy.writes[0].scratch, 0);
    ASSERT_EQ(copy.writes[1].scratch, -1);
    ASSERT_EQ(copy.writes[2].scratch, 0);
    ASSERT_EQ(copy.writes[4].row, 3u);
    const detail::RecurrentMove idle(8, -1, 0, src, 2);
    ASSERT_TRUE(idle.writes.empty());
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiCoreCmdBuffer cmd(nc);
        ring.emit(cmd, 4, 0, 16u << 20, 2u << 20, 1u << 20);
        for (uint32_t c = 0; c < nc; ++c) ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 8u);
    }
    bool invalid = false;
    try { detail::RecurrentMove bad(4, -1, 0, src + 2, 1); }
    catch (const std::invalid_argument&) { invalid = true; }
    ASSERT_TRUE(invalid);
}

TEST_CASE(test_short_gdn_matches_decode_state_round_trips_only_within_bound) {
    auto ops = [](uint32_t m, bool serial, bool bf16) {
        MultiCoreCmdBuffer cmd;
        GdnCoreConfig cfg;
        cfg.M = m;
        cfg.num_k_heads = cfg.num_v_heads = 4;
        cfg.head_dim = 128;
        cfg.conv_kernel = 4;
        cfg.serial_short = serial;
        cfg.rec_state_bf16 = bf16;
        ASSERT_TRUE(emit_gdn_core_4core(cmd, cfg) <= kLaneSize);
        return cmd.core(0).bdc_cmd_count();
    };
    for (bool bf16 : {false, true}) {
        ASSERT_EQ(ops(1, false, bf16), ops(1, true, bf16));
        ASSERT_EQ(ops(33, false, bf16), ops(33, true, bf16));
        ASSERT_TRUE(ops(13, true, bf16) != ops(13, false, bf16));
    }
    // Count state casts within each schedule. Grouping the broadcasts
    // changes the cost of the FP32 path, independently of state rounding.
    ASSERT_EQ(ops(4, false, true), ops(4, false, false) + 2u);
    for (uint32_t m : {2u, 4u, 8u, 13u, 31u, 32u}) {
        ASSERT_EQ(ops(m, true, true), ops(m, true, false) + 2u * m);
    }
}

TEST_CASE(test_gdn_bf16_state_and_multistream_fa_decode) {
    // 1. GDN Core multi-seq decode with both rec_state_bf16=true and rec_state_bf16=false
    for (bool bf16_state : {false, true}) {
        for (uint32_t B : {1u, 2u, 4u, 8u}) {
            MultiCoreCmdBuffer cmd;
            GdnCoreConfig gdn;
            gdn.M = B;
            gdn.n_seqs = B;
            gdn.num_k_heads = 16;
            gdn.num_v_heads = 32;
            gdn.head_dim = 128;
            gdn.conv_kernel = 4;
            gdn.conv_state_slot_stride = 8192u * 4u * 4u;
            gdn.rec_state_slot_stride = 32u * 128u * 128u * 4u;
            gdn.rec_state_bf16 = bf16_state;
            uint32_t peak = emit_gdn_core_4core(cmd, gdn);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
            }
        }
    }

    // 2. Multi-stream FA decode across B=1/2/4/8, kv_bucket=64/256/512, gated & standard GQA
    for (bool gated : {false, true}) {
        for (uint32_t kv_b : {64u, 256u, 512u}) {
            for (uint32_t B : {1u, 2u, 4u, 8u}) {
                MultiCoreCmdBuffer cmd;
                GqaAttentionConfig fa;
                fa.M = B;
                fa.n_streams = B;
                fa.kv_bucket = kv_b;
                fa.max_seq = 4096;
                fa.n_heads = gated ? 16u : 24u;
                fa.n_kv_heads = gated ? 4u : 8u;
                fa.head_dim = gated ? 256u : 128u;
                fa.rotary_dim = gated ? 64u : 128u;
                fa.has_qk_norm = gated;
                fa.attn_output_gate = gated;
                fa.per_token_kv_write = (B > 1u);
                fa.per_stream_kv_read = (B > 1u);
                uint32_t peak = emit_gqa_attention_4core(cmd, fa);
                ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
                cmd.finalize();
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 10u);
                    ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 5u);
                }
            }
        }
    }
}

TEST_CASE(test_ncore_ops_and_layers_1_2_4_cores) {
    const uint32_t H = 2560, F = 9216, n_q = 16, n_kv = 4, D = 256, R = 64;

    // 1. Standalone column-tiled ops on 1-core (largest width F=9216) must fit within 256 KiB/lane LMEM
    for (uint32_t nc : {1u, 2u, 4u}) {
        {
            MultiCoreCmdBuffer cmd(nc);
            SwiGluConfig sc;
            sc.M = 64; sc.ffn_size = F;
            uint32_t peak = emit_swiglu_4core(cmd, sc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = nc; c < kCoreNum; ++c) ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
        }
        {
            MultiCoreCmdBuffer cmd(nc);
            ResidualAddConfig rc;
            rc.M = 64; rc.hidden = F;
            uint32_t peak = emit_residual_add_4core(cmd, rc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = nc; c < kCoreNum; ++c) ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
        }
        {
            MultiCoreCmdBuffer cmd(nc);
            PosEmbedBilinearConfig pc;
            pc.grid_h = 16; pc.grid_w = 16; pc.hidden = 1024;
            uint32_t peak = emit_pos_embed_bilinear_4core(cmd, pc);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = nc; c < kCoreNum; ++c) ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
        }
    }

    // 2. Full Qwen3.5-4B hybrid layers (GDN + Gated FA) + OutputHead across 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t M : {1u, 4u, 64u, 512u}) {
            auto neuron = plan_neuron_layout(M, H, F, n_q, n_kv, D, true, 16, 32, 128);
            auto rm = plan_rope_mask_layout(M, R, (M <= 4u) ? 256u : 512u);

            for (bool is_gdn : {false, true}) {
                TransformerLayerConfig cfg;
                cfg.M = M;
                cfg.kv_bucket = (M <= 4u) ? 256u : 512u;
                cfg.max_seq = 4096;
                cfg.hidden_size = H;
                cfg.ffn_size = F;
                cfg.n_heads = n_q;
                cfg.n_kv_heads = n_kv;
                cfg.head_dim = D;
                cfg.rotary_dim = R;
                cfg.is_gdn = is_gdn;
                cfg.gdn_chunkwise_wy = (M > 1u);
                cfg.gdn_num_k_heads = 16;
                cfg.gdn_num_v_heads = 32;
                cfg.gdn_head_dim = 128;
                cfg.gdn_conv_kernel = 4;
                cfg.has_qk_norm = !is_gdn;
                cfg.attn_output_gate = !is_gdn;
                cfg.quant.is_gdn = is_gdn;
                cfg.neuron = neuron;
                cfg.rope_mask = rm;
                if (M == 4u) {
                    cfg.fa_n_streams = 4u;
                    cfg.fa_per_token_kv_write = true;
                    cfg.fa_per_stream_kv_read = true;
                    cfg.gdn_n_seqs = 4u;
                    cfg.gdn_conv_slot_stride = 8192u * 4u * 4u;
                    cfg.gdn_rec_slot_stride = 32u * 128u * 128u * 4u;
                }

                MultiCoreCmdBuffer cmd = jit_transformer_layer_4core(cfg, nc);
                ASSERT_EQ(cmd.num_cores(), nc);
                if (M == 512u) {
                    using detail::LayerPart;
                    const auto ffn = detail::jit_layer_part_4core(cfg, LayerPart::Ffn, nc, 0);
                    auto other = cfg;
                    other.is_gdn = other.quant.is_gdn = !cfg.is_gdn;
                    other.quant.q_bits = other.quant.qkv_bits = 6;
                    other.quant.o_bits = other.quant.ssm_out_bits = 5;
                    const auto alternate = detail::jit_layer_part_4core(other, LayerPart::Ffn, nc, 0);
                    for (uint32_t c = 0; c < nc; ++c) {
                        ASSERT_TRUE(ffn.core(c).gdma_bytes() == alternate.core(c).gdma_bytes());
                        ASSERT_TRUE(ffn.core(c).bdc_bytes() == alternate.core(c).bdc_bytes());
                    }
                    if (is_gdn) {
                        const auto gdn = detail::jit_layer_part_4core(cfg, LayerPart::Recurrent, nc, 0);
                        ASSERT_EQ(cmd.patch_table().size(), gdn.patch_table().size() + ffn.patch_table().size());
                    } else {
                        const auto out = detail::jit_layer_part_4core(cfg, LayerPart::Output, nc, 0);
                        const auto norm = detail::jit_layer_part_4core(cfg, LayerPart::OutputNorm, nc, 0);
                        ASSERT_EQ(out.patch_table().size(), norm.patch_table().size() + ffn.patch_table().size());
                    }
                }
                if (!is_gdn && M == 512u) {
                    using detail::LayerPart;
                    const auto qkv = detail::jit_layer_part_4core(cfg, LayerPart::Qkv, nc, 0);
                    const auto fa = detail::jit_layer_part_4core(cfg, LayerPart::Attention, nc, 0);
                    const auto out = detail::jit_layer_part_4core(cfg, LayerPart::Output, nc, 0);
                    const auto update = jit_transformer_kv_update_4core(cfg, nc, 0);
                    const auto kv_count = [](const MultiCoreCmdBuffer& x, uint32_t slot) {
                        size_t n = 0;
                        for (const auto& p : x.patch_table())
                            if ((p.role == PatchRole::KvCacheK || p.role == PatchRole::KvCacheV) &&
                                p.slot_id == slot) ++n;
                        return n;
                    };
                    for (const auto slot : {kSlotKvKWrite, kSlotKvVWrite}) {
                        ASSERT_TRUE(kv_count(fa, slot) > 0);
                        ASSERT_EQ(kv_count(update, slot), kv_count(fa, slot));
                    }
                    ASSERT_EQ(kv_count(update, kSlotKvKRead), 0u);
                    ASSERT_EQ(kv_count(update, kSlotKvVRead), 0u);
                    auto read_only = cfg;
                    read_only.fa_skip_kv_write = true;
                    bool rejected = false;
                    try {
                        (void)jit_transformer_kv_update_4core(read_only, nc, 0);
                    } catch (const std::invalid_argument&) {
                        rejected = true;
                    }
                    ASSERT_TRUE(rejected);
                    // Neither projection may depend on max_seq, mask shape or KV span.
                    auto wide = cfg;
                    wide.kv_bucket = 2048;
                    wide.max_seq *= 2;
                    wide.fa_causal_suffix = true;
                    wide.rope_mask = plan_rope_mask_layout(M, R, wide.kv_bucket, true);
                    const auto q2 = detail::jit_layer_part_4core(wide, LayerPart::Qkv, nc, 0);
                    const auto o2 = detail::jit_layer_part_4core(wide, LayerPart::Output, nc, 0);
                    for (uint32_t c = 0; c < nc; ++c) {
                        ASSERT_TRUE(qkv.core(c).gdma_bytes() == q2.core(c).gdma_bytes());
                        ASSERT_TRUE(qkv.core(c).bdc_bytes() == q2.core(c).bdc_bytes());
                        ASSERT_TRUE(out.core(c).gdma_bytes() == o2.core(c).gdma_bytes());
                        ASSERT_TRUE(out.core(c).bdc_bytes() == o2.core(c).bdc_bytes());
                        ASSERT_EQ(cmd.core(c).patch_slots().size(), qkv.core(c).patch_slots().size() +
                                  fa.core(c).patch_slots().size() + out.core(c).patch_slots().size());
                    }
                }
                if (M == 64u) {
                    auto native = cfg;
                    native.use_multi_proj = true;
                    native.use_fused_swiglu = false;
                    auto& q = native.quant;
                    q.q_bits = q.k_bits = q.v_bits = q.o_bits = 16;
                    q.qkv_bits = q.z_bits = q.ssm_out_bits = q.alpha_bits = q.beta_bits = 16;
                    q.gate_bits = q.up_bits = q.down_bits = 16;
                    const auto bf = jit_transformer_layer_4core(native, nc);
                    bool gate = false, input = false;
                    for (const auto& slot : bf.patch_table()) {
                        ASSERT_TRUE(slot.role != PatchRole::ScaleZp);
                        if (slot.role != PatchRole::Weight) continue;
                        gate |= slot.slot_id == kSlotGateProj;
                        input |= slot.slot_id == (is_gdn ? kSlotGdnAlphaProj : kSlotQProj);
                    }
                    ASSERT_TRUE(input && gate);
                }
                for (uint32_t c = 0; c < nc; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
                    ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
                    ASSERT_EQ(cmd.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
                    ASSERT_EQ(cmd.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
                }
                for (uint32_t c = nc; c < kCoreNum; ++c) {
                    ASSERT_EQ(cmd.core(c).bdc_cmd_count(), 0u);
                    ASSERT_EQ(cmd.core(c).gdma_cmd_count(), 0u);
                }
            }
        }

        OutputHeadConfig hcfg;
        hcfg.hidden_size = H;
        hcfg.vocab_size = 248320;
        hcfg.lm_head_bits = 6;
        hcfg.tag_input = 13;
        MultiCoreCmdBuffer head = jit_output_head_4core(hcfg, nc);
        ASSERT_EQ(head.num_cores(), nc);
        for (uint32_t c = 0; c < nc; ++c) {
            ASSERT_TRUE(head.core(c).bdc_cmd_count() > 0u);
            ASSERT_TRUE(head.core(c).gdma_cmd_count() > 0u);
        }
        for (uint32_t c = nc; c < kCoreNum; ++c) {
            ASSERT_EQ(head.core(c).bdc_cmd_count(), 0u);
            ASSERT_EQ(head.core(c).gdma_cmd_count(), 0u);
        }
    }
}

TEST_CASE(separate_attn_gate_and_non_rope_vision_attn_1_2_4_cores) {
    // 1. Separate attention output gate projection across Decode, CB, Prefill, 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t M : {1u, 4u, 32u}) {
            const uint32_t H = 512, FFN = 1024, NH = 8, NKV = 2, D = 64;
            auto neuron = plan_neuron_layout(M, H, FFN, NH, NKV, D,
                                             /*attn_output_gate=*/false, 0, 0, 0,
                                             /*allocate_gate_up=*/true,
                                             /*separate_attn_gate=*/true);
            ASSERT_TRUE(neuron.attn_gate != 0u);
            ASSERT_TRUE(neuron.k >= neuron.attn_gate + static_cast<uint64_t>(M) * NH * D * 2ULL);

            TransformerLayerConfig cfg;
            cfg.M = M;
            cfg.hidden_size = H;
            cfg.ffn_size = FFN;
            cfg.n_heads = NH;
            cfg.n_kv_heads = NKV;
            cfg.head_dim = D;
            cfg.kv_bucket = 64;
            cfg.max_seq = 512;
            cfg.attn_output_gate = true;
            cfg.attn_output_gate_separate = true;
            cfg.has_attn_gate_bias = (M == 1u);
            cfg.neuron = neuron;
            cfg.rope_mask = plan_rope_mask_layout(M, D, 64);

            auto cmd = jit_transformer_layer_4core(cfg, nc);
            bool saw_gate_w = false, saw_gate_b = false;
            for (const auto& sl : cmd.patch_table()) {
                if (sl.role == PatchRole::Weight && sl.slot_id == kSlotAttnGateProj) saw_gate_w = true;
                if (sl.role == PatchRole::Bias && sl.slot_id == kSlotAttnGateBias) saw_gate_b = true;
            }
            ASSERT_TRUE(saw_gate_w);
            ASSERT_EQ(saw_gate_b, cfg.has_attn_gate_bias);

            LayerWeightOffsets w;
            w.attn_norm_w = 0x1000; w.q_w = 0x2000; w.q_q = 0x3000;
            w.attn_gate_w = 0x4000; w.attn_gate_q = 0x5000; w.attn_gate_b = 0x6000;
            w.k_w = 0x7000; w.k_q = 0x8000; w.v_w = 0x9000; w.v_q = 0xA000;
            w.o_w = 0xB000; w.o_q = 0xC000; w.ffn_norm_w = 0xD000;
            w.gate_w = 0xE000; w.gate_q = 0xF000; w.up_w = 0x10000; w.up_q = 0x11000;
            w.down_w = 0x12000; w.down_q = 0x13000;
            MultiCoreCmdBuffer patched = cmd;
            ASSERT_TRUE(patch_layer_cmd_buffer(patched, w, 0x20000, 0x30000) > 20u);
            // Rollback bit-exact check
            patch_layer_cmd_buffer(patched, LayerWeightOffsets{}, 0, 0);
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(patched.core(c).gdma_bytes() == cmd.core(c).gdma_bytes());
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
            }
        }
    }

    // 2. Non-RoPE planar Q/K/V Vision Attention (self-attn & cross-attn S_kv != S, D=72 & D=64)
    for (uint32_t D : {64u, 72u}) {
        for (bool cross : {false, true}) {
            const uint32_t S_q = cross ? 64u : 196u;
            const uint32_t S_kv = 196u;
            const uint32_t NH = 16u;
            uint32_t s_kv_pad = 0, b_kv = 0;
            plan_vision_attention_scratch(S_kv, D, s_kv_pad, b_kv);
            ASSERT_TRUE(s_kv_pad >= S_kv && b_kv > 0);

            MultiCoreCmdBuffer cmd;
            VisionAttentionConfig va;
            va.S = S_q;
            va.S_kv = S_kv;
            va.n_heads = NH;
            va.head_dim = D;
            va.apply_rope = false;
            va.qkv_planar = true;
            va.attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
            va.offset_qkv = 0;
            va.offset_k_in = cross ? (static_cast<uint64_t>(S_q) * NH * D * 2ULL) : 0ULL;
            va.offset_v_in = cross ? (va.offset_k_in + static_cast<uint64_t>(S_kv) * NH * D * 2ULL) : 0ULL;
            va.offset_k_rot = 0x400000ULL;
            va.offset_v_pad = 0x800000ULL;
            va.offset_out = 0xC00000ULL;
            uint32_t peak = emit_vision_attention_4core(cmd, va);
            ASSERT_TRUE(peak > 0 && peak <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 10u);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 10u);
            }
        }
    }
}

TEST_CASE(generic_geglu_4norm_ple_vnorm_softcap_jit) {
    // 1. Logit softcap & Clamp primitives across 1/2/4 cores
    for (uint32_t nc : {1u, 2u, 4u}) {
        for (uint32_t M : {1u, 4u}) {
            MultiCoreCmdBuffer cmd(nc);
            LogitSoftcapConfig sc;
            sc.M = M;
            sc.N = 512;
            sc.cap = 20.0f;
            uint32_t p0 = emit_logit_softcap_4core(cmd, sc);
            ASSERT_TRUE(p0 > 0 && p0 <= kLaneSize);

            ClampConfig cc;
            cc.M = M;
            cc.N = 256;
            cc.min_val = -5.0f;
            cc.max_val = 5.0f;
            uint32_t p1 = emit_clamp_4core(cmd, cc);
            ASSERT_TRUE(p1 > 0 && p1 <= kLaneSize);
            cmd.finalize();
            for (uint32_t c = 0; c < nc; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 0);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 0);
            }
        }
    }

    // 2. Unweighted RMSNorm + weighted scale + ResidualAdd with patchable scalar out_scale
    {
        MultiCoreCmdBuffer cmd(4u);
        RmsNormConfig rn;
        rn.M = 4;
        rn.hidden = 256;
        rn.has_weight = false;
        rn.weight_scale = 0.70710678f;
        ASSERT_TRUE(emit_rmsnorm_4core(cmd, rn) <= kLaneSize);

        ResidualAddConfig ra;
        ra.M = 4;
        ra.hidden = 256;
        ra.has_out_scale = true;
        ra.out_scale_slot_id = kSlotLayerOutScale;
        ASSERT_TRUE(emit_residual_add_4core(cmd, ra) <= kLaneSize);
        cmd.finalize();
        bool saw_scale_slot = false;
        for (const auto& e : cmd.patch_table()) {
            if (e.slot_id == kSlotLayerOutScale) saw_scale_slot = true;
        }
        ASSERT_TRUE(saw_scale_slot);
    }

    // 3. Gated PLE prologue + 4-Norm GEGLU + V-RMSNorm + Gated PLE + out_scale full layer + patch rollback
    for (uint32_t M : {1u, 8u}) {
        const uint32_t H = 256, FFN = 512, PLE = 128, NH = 4, NKV = 2, D = 64, L = 4;
        NeuronLayout nl = plan_neuron_layout(M, H, FFN, NH, NKV, D, false, 0, 0, 0, false, false, PLE, L);
        ASSERT_TRUE(nl.ple_inp > 0 && nl.ple_gate > 0);

        MultiCoreCmdBuffer pcmd(4u);
        GatedPlePrologueConfig pcfg;
        pcfg.M = M;
        pcfg.hidden_size = H;
        pcfg.n_layers = L;
        pcfg.ple_dim = PLE;
        pcfg.proj_norm_scale = 0.70710678f;
        pcfg.proj_bits = 16;
        pcfg.offset_hidden = nl.hidden;
        pcfg.offset_ple_tok_embd = nl.ple_tok_embd;
        pcfg.offset_ple_inp = nl.ple_inp;
        uint16_t pmsg = 0x18;
        emit_gated_ple_prologue_4core(pcmd, pcfg, pmsg);
        pcmd.finalize();
        ASSERT_TRUE(pcmd.core(0).bdc_cmd_count() > 0);

        for (bool skip_kv : {false, true}) {
            TransformerLayerConfig cfg;
            cfg.M = M;
            cfg.kv_bucket = 64;
            cfg.max_seq = 128;
            cfg.hidden_size = H;
            cfg.ffn_size = FFN;
            cfg.n_heads = NH;
            cfg.n_kv_heads = NKV;
            cfg.head_dim = D;
            cfg.rotary_dim = D;
            cfg.has_qk_norm = true;
            cfg.has_v_norm = !skip_kv;
            cfg.fa_skip_kv_write = skip_kv;
            cfg.k_eq_v = !skip_kv;
            cfg.has_attn_post_norm = true;
            cfg.has_ffn_post_norm = true;
            cfg.has_out_scale = true;
            cfg.ffn_glu_act = GluAct::GeluTanh;
            cfg.has_gated_ple = true;
            cfg.ple_dim = PLE;
            cfg.ple_total_dim = L * PLE;
            cfg.neuron = nl;
            cfg.rope_mask = plan_rope_mask_layout(M, D, 64);

            MultiCoreCmdBuffer cmd = jit_transformer_layer_4core(cfg, 4u);
            LayerWeightOffsets w;
            w.attn_norm_w = 0x1000; w.q_w = 0x2000; w.q_q = 0x3000;
            w.k_w = 0x4000; w.k_q = 0x5000; w.v_w = 0x6000; w.v_q = 0x7000;
            w.o_w = 0x8000; w.o_q = 0x9000; w.q_norm_w = 0xA000; w.k_norm_w = 0xB000;
            w.attn_post_norm_w = 0xC000; w.ffn_norm_w = 0xD000;
            w.gate_w = 0xE000; w.gate_q = 0xF000; w.up_w = 0x10000; w.up_q = 0x11000;
            w.down_w = 0x12000; w.down_q = 0x13000; w.ffn_post_norm_w = 0x14000;
            w.ple_gate_w = 0x15000; w.ple_gate_q = 0x16000;
            w.ple_proj_w = 0x17000; w.ple_proj_q = 0x18000;
            w.ple_post_norm_w = 0x19000; w.ple_inp_off = 0x4000;
            w.out_scale = 0x1A000;
            MultiCoreCmdBuffer patched = cmd;
            ASSERT_TRUE(patch_layer_cmd_buffer(patched, w, 0x20000, 0x30000) > 20u);
            patch_layer_cmd_buffer(patched, LayerWeightOffsets{}, 0, 0);
            for (uint32_t c = 0; c < 4u; ++c) {
                ASSERT_TRUE(patched.core(c).gdma_bytes() == cmd.core(c).gdma_bytes());
            }
        }
    }

    // 4. Split-2D NeoX RoPE + Q/K-Norm + unweighted V-Norm VisionAttention + Softcapped Output Head
    {
        VisionAttentionConfig va;
        va.S = 64;
        va.S_kv = 64;
        va.n_heads = 8;
        va.head_dim = 64;
        va.apply_rope = true;
        va.rope_split_2d = true;
        va.qkv_planar = true;
        va.has_qk_norm = true;
        va.has_v_norm = true;
        va.attn_scale = 1.0f;
        va.offset_k_rot = 0x100000ULL;
        va.offset_v_pad = 0x200000ULL;
        va.offset_out = 0x300000ULL;
        MultiCoreCmdBuffer vcmd(4u);
        ASSERT_TRUE(emit_vision_attention_4core(vcmd, va) <= kLaneSize);
        vcmd.finalize();
        ASSERT_TRUE(vcmd.core(0).bdc_cmd_count() > 10u);

        for (uint32_t bits : {4u, 16u}) {
            OutputHeadConfig hc;
            hc.M = 2;
            hc.hidden_size = 256;
            hc.vocab_size = 512;
            hc.lm_head_bits = bits;
            hc.logit_softcap = 20.0f;
            auto hcmd = jit_output_head_4core(hc, 4u);
            ASSERT_TRUE(hcmd.core(0).bdc_cmd_count() > 0);
        }
    }
}

TEST_CASE(splitk_decode_gqa_attention_shards_across_idle_cores) {
    // 1-KV-head (4-way Split-K, TP=2 Qwen3.6/Qwen4) and 2-KV-head (2-way Split-K, 1-chip)
    for (uint32_t n_kv : {1u, 2u}) {
        const uint32_t n_heads = n_kv * 8u;
        const uint32_t D = 256u;
        const NeuronLayout nl = plan_neuron_layout(1u, 2048u, 512u, n_heads, n_kv, D, /*attn_output_gate=*/true);
        ASSERT_TRUE(nl.fa_splitk != UINT64_MAX);
        ASSERT_TRUE(nl.fa_splitk < nl.total_bytes);

        GqaAttentionConfig ac;
        ac.M = 1u;
        ac.kv_bucket = 2048u;
        ac.max_seq = 4096u;
        ac.n_heads = n_heads;
        ac.n_kv_heads = n_kv;
        ac.head_dim = D;
        ac.rotary_dim = 64u;
        ac.has_qk_norm = true;
        ac.attn_output_gate = true;
        ac.offset_q = nl.q;
        ac.offset_k = nl.k;
        ac.offset_v = nl.v;
        ac.offset_out = nl.attn_out;
        ac.offset_splitk_scratch = nl.fa_splitk;
        ac.kv_ready_msg_id = 0x20u;
        ac.splitk_ready_msg_id = 0x21u;
        ac.emit_end_barrier = true;
        ac.barrier_msg_id = 0x22u;
        ASSERT_TRUE(ac.can_shard_splitk(4u));

        MultiCoreCmdBuffer cmd(4u);
        const uint32_t peak = emit_gqa_attention_4core(cmd, ac);
        ASSERT_TRUE(peak > 0u && peak <= kLaneSize);
        cmd.finalize();
        for (uint32_t c = 0; c < 4u; ++c) {
            ASSERT_TRUE(cmd.core(c).bdc_cmd_count() > 20u);
            ASSERT_TRUE(cmd.core(c).gdma_cmd_count() > 20u);
        }

        // Small kv_bucket falls back cleanly to standard KV-head sharding without Split-K
        GqaAttentionConfig small_ac = ac;
        small_ac.kv_bucket = 256u;
        ASSERT_TRUE(!small_ac.can_shard_splitk(4u));
        MultiCoreCmdBuffer cmd_small(4u);
        ASSERT_TRUE(emit_gqa_attention_4core(cmd_small, small_ac) <= kLaneSize);
        cmd_small.finalize();
        ASSERT_TRUE(cmd_small.core(0).bdc_cmd_count() > 0u);
    }

    // 4-KV-head topology does not allocate fa_splitk or enable Split-K
    const NeuronLayout nl4 = plan_neuron_layout(1u, 2048u, 512u, 16u, 4u, 128u);
    ASSERT_EQ(nl4.fa_splitk, UINT64_MAX);
}

int main() {
    return test_fw::run_all("test_jit_ops_layer");
}
