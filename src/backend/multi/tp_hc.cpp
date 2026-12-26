#include "execute.hpp"
#include "sharding.hpp"
#include "backend/buffer.hpp"
#include "backend/conversion.hpp"
#include "backend/hc/ops.hpp"
#include "backend/hc/request.hpp"
#include "backend/moe/ops.hpp"
#include "backend/sampling.hpp"
#include "backend/sequence.hpp"
#include "backend/tensor.hpp"
#include "backend/workers.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "embedding_rows.hpp"
#include "expert_gather.hpp"
#include "qsa_pool.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace cv84x6::backend {

namespace {

// ============================================================================
// ION-Resident Sharded PLE Table Cache (eliminates random NVMe page faults
// on low-RAM hosts while keeping Host RSS strictly bounded during streaming!)
// ============================================================================

struct PleIonShard {
    IonBuffer ion;
    const uint8_t* mapped = nullptr;
    uint64_t row_begin = 0;
    uint64_t row_end = 0;
};

struct PleIonCache {
    const void* table_data = nullptr;
    size_t table_bytes = 0;
    uint64_t total_rows = 0;
    size_t row_stride = 0;
    bool ready = false;
    bool attempted = false;
    std::vector<PleIonShard> shards;

    void reset() {
        shards.clear();
        table_data = nullptr;
        table_bytes = 0;
        total_rows = 0;
        row_stride = 0;
        ready = false;
        attempted = false;
    }

    bool ensure_loaded(BackendContext& ctx, const ggml_tensor* table) {
        if (!table || !table->data || !ggml_is_contiguous(table)) return false;
        // Opt-in: streaming a 10+ GiB PLE table synchronously adds heavy cold-start I/O on low-RAM boards.
        if (!env_flag("CV84X6_PLE_ION_CACHE") || env_flag("CV84X6_NO_PLE_ION_CACHE")) return false;
        const size_t total_b = ggml_nbytes(table);
        if (ready && table_data == table->data && table_bytes == total_b) return true;
        if (attempted && table_data == table->data && table_bytes == total_b) return false;

        reset();
        attempted = true;
        table_data = table->data;
        table_bytes = total_b;
        total_rows = static_cast<uint64_t>(table->ne[1]);
        row_stride = table->nb[1];
        if (total_rows == 0 || row_stride == 0) return false;

        const size_t n_ranks = ctx.multi_sub_ctxs.size();
        if (n_ranks == 0) return false;

        // Reserve 2.5 GiB headroom per card for KV cache, scratch, and compiled plans.
        const size_t reserve_mib = static_cast<size_t>(std::max(512, env_int("CV84X6_PLE_ION_RESERVE_MIB", 2560)));
        const size_t reserve_b = reserve_mib << 20;
        std::vector<size_t> usable(n_ranks, 0);
        size_t total_usable = 0;
        for (size_t r = 0; r < n_ranks; ++r) {
            size_t free_b = 0, tot_b = 0;
            if (ctx.multi_sub_ctxs[r]->dev_ctx->query_memory(free_b, tot_b) && free_b > reserve_b) {
                usable[r] = (free_b - reserve_b) & ~static_cast<size_t>(4095u);
                total_usable += usable[r];
            }
        }
        const size_t aligned_need = align_up_sz(total_b, 4096u);
        if (total_usable < aligned_need) {
            return false;
        }

        // Fill Rank 0 (mapped SoC ION -> ~0.1 us zero-ioctl lookup!) first, then spill remaining rows to Rank 1..N-1.
        std::vector<PleIonShard> built;
        uint64_t cur_row = 0;
        for (size_t r = 0; r < n_ranks && cur_row < total_rows; ++r) {
            if (usable[r] < row_stride) continue;
            const uint64_t max_rows_r = usable[r] / row_stride;
            const uint64_t take = std::min(total_rows - cur_row, max_rows_r);
            if (take == 0) continue;
            const size_t shard_bytes = align_up_sz(static_cast<size_t>(take) * row_stride, 4096u);
            auto& sc = *ctx.multi_sub_ctxs[r];
            BareRuntime* rt = sc.dev_ctx->ensure_runtime();
            if (!rt) {
                built.clear();
                return false;
            }
            PleIonShard sh;
            sh.row_begin = cur_row;
            sh.row_end = cur_row + take;
            try {
                sh.ion = rt->alloc_ion(shard_bytes);
            } catch (...) {
                built.clear();
                return false;
            }
            const bool mapped = sc.opt_mmap_ion && sh.ion.map() != nullptr;
            uint8_t* dst_mapped = mapped ? static_cast<uint8_t*>(sh.ion.map()) : nullptr;

            // Stream in bounded 8 MiB chunks and drop Linux page cache immediately (zero OOM on 2.6 GiB RAM!).
            constexpr size_t kChunkBytes = 8u << 20;
            const auto* src_base = static_cast<const uint8_t*>(table->data);
            const size_t copy_total = static_cast<size_t>(take) * row_stride;
            const size_t base_off = static_cast<size_t>(cur_row) * row_stride;
            for (size_t off = 0; off < copy_total; off += kChunkBytes) {
                const size_t n = std::min(kChunkBytes, copy_total - off);
                const uint8_t* src_p = src_base + base_off + off;
                if (dst_mapped) {
                    // Host-only read cache on mapped SoC ION: no NPU flush needed.
                    std::memcpy(dst_mapped + off, src_p, n);
                } else {
                    sh.ion.upload(src_p, n, off);
                }
#ifdef __linux__
                const size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
                if (pg > 0) {
                    const uintptr_t p0 = reinterpret_cast<uintptr_t>(src_p) & ~(pg - 1u);
                    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(src_p) + n) & ~(pg - 1u);
                    if (p1 > p0) {
                        (void)madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_DONTNEED);
                    }
                }
#endif
            }
            sh.mapped = dst_mapped;
            built.push_back(std::move(sh));
            cur_row += take;
        }
        if (cur_row < total_rows) {
            built.clear();
            return false;
        }
        shards = std::move(built);
        ready = true;
        if (ctx.debug || env_flag("CV84X6_GGML_DEBUG") || env_int("CV84X6_TP_PROFILE", 0) > 0) {
            std::fprintf(stderr, "[cv84x6-tp-hc] ION-resident PLE table cached: %.2f GiB across %zu shards",
                         static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0), shards.size());
            for (size_t s = 0; s < shards.size(); ++s) {
                std::fprintf(stderr, " [s%zu:%s rows=%llu..%llu]",
                             s, shards[s].mapped ? "mmap" : "dma",
                             static_cast<unsigned long long>(shards[s].row_begin),
                             static_cast<unsigned long long>(shards[s].row_end));
            }
            std::fprintf(stderr, "\n");
        }
        return true;
    }

    void gather_rows(GgmlType type, const int32_t* ids, uint32_t count,
                     uint32_t width, float scale, uint16_t* dst) {
        const size_t out_row_b = static_cast<size_t>(width) * sizeof(uint16_t);
        std::vector<uint8_t> dma_tmp;
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t id = ids[i];
            uint16_t* out = dst + static_cast<size_t>(i) * width;
            if (id < 0 || static_cast<uint64_t>(id) >= total_rows) {
                std::memset(out, 0, out_row_b);
                continue;
            }
            const uint64_t uid = static_cast<uint64_t>(id);
            const PleIonShard* hit = nullptr;
            for (const auto& sh : shards) {
                if (uid >= sh.row_begin && uid < sh.row_end) {
                    hit = &sh;
                    break;
                }
            }
            if (!hit) {
                std::memset(out, 0, out_row_b);
                continue;
            }
            const size_t rel_off = static_cast<size_t>(uid - hit->row_begin) * row_stride;
            if (hit->mapped) {
                dequantize_raw_to_bf16(hit->mapped + rel_off, width, type, out, scale);
            } else {
                dma_tmp.resize(row_stride);
                hit->ion.download(dma_tmp.data(), row_stride, rel_off);
                dequantize_raw_to_bf16(dma_tmp.data(), width, type, out, scale);
            }
        }
    }
};

// ============================================================================
// Cached 1-Launch Fused C2C Plan for HC+PLE+QSA+GDN/FA+MoE
// ============================================================================

struct TpHcRankPlan {
    NeuronLayout neuron{};
    MoeScratchLayout moe{};
    Qwen4ScratchLayout hc{};
    RopeMaskLayout rope{};
    uint64_t moe_base = 0;
    uint64_t q4_base = 0;
    size_t raw_base = 0;
    size_t raw_stride = 0;
    size_t guard_base = 0;
    size_t route_score_bytes = 0;
    size_t guard_stride = 0;
    size_t guard_bytes = 0;
    uint32_t M = 1;
    uint32_t kv_bucket = 64;
    uint32_t qsa_sparse_kv_b = 0;
    uint32_t qsa_score_width = 0;
    uint64_t qsa_indices_off = 0;
    uint32_t qsa_bcast_bytes = 0;
    size_t rope_total_bytes = 0;
    uint32_t vocab_rank = 0;
    uint8_t ple_conv_tag = 16;
    bool c2c_bcast_inputs = false;
    bool c2c_bcast_bf16_only = false;
    bool use_qsa_sparse = false;
    bool direct_archive = false;
    bool join_scores = false;

    std::vector<detail::StaticProgram> fused_segs;
    std::vector<detail::StaticProgram> fused_segs_joined;
    std::vector<size_t> qsa_seg_layers;
    uint64_t prep_addrs_hash = 0;
    std::vector<PreparedLaunch> seg_preps;
    std::vector<PreparedLaunch> seg_preps_joined;
    std::vector<int32_t> seg_pool_slot_idx;
    int32_t fused_kv_r_idx = -1;
    int32_t fused_kv_w_idx = -1;
    uint32_t n_kv_r_slots = 0;
    uint32_t n_kv_w_slots = 0;
};

struct TpHcPrefillRankPlan {
    NeuronLayout neuron{};
    MoeScratchLayout moe{};
    Qwen4ScratchLayout hc{};
    RopeMaskLayout rope{};
    uint64_t moe_base = 0;
    uint64_t q4_base = 0;
    uint32_t M = 0;
    uint32_t kv_bucket = 64;
    uint32_t max_experts = 0;
    bool use_qsa_sparse = false;
    bool equal_ms = false;
    bool c2c_bcast_inputs = false;
    bool c2c_bcast_qsa_mask = false;
    uint64_t qsa_mask_bf16_off = 0;
    size_t rope_total_bytes = 0;
    uint32_t n_streams = 1;
    std::vector<uint32_t> prefill_selection;
    uint64_t prefill_iota_off = 0;

    detail::StaticProgram hc_init_cmd;
    detail::StaticProgram ple_cmd;
    size_t ple_layer_idx = SIZE_MAX;
    detail::StaticProgram last_combine_cmd;
    std::vector<detail::StaticProgram> attn_cmds;     // GDN or dense FA (+ C2C + PostAttn + Router_r0 / Shexp_r1)
    std::vector<detail::StaticProgram> qsa_pre_cmds;  // Sparse QSA FA pre-score (HcMix+QsaPrep+Qkv+KvWrite)
    std::vector<detail::StaticProgram> qsa_post_cmds; // Sparse QSA FA post-score (Gqa+Wo+C2C+PostAttn+Router_r0/Shexp_r1)
    std::vector<detail::StaticProgram> shexp_cmds;    // Rank 0 static SharedExp_i
};

struct TpHcCache {
    static constexpr size_t kMaxPlans = 16;
    PleIonCache ple_ion;
    std::unordered_map<uint64_t, std::vector<TpHcRankPlan>> c2c_plans;
    std::deque<uint64_t> c2c_lru;
    std::unordered_map<uint64_t, std::vector<TpHcPrefillRankPlan>> prefill_plans;
    std::deque<uint64_t> prefill_lru;
};

TpHcCache& ensure_tp_hc_cache(BackendContext& ctx) {
    if (!ctx.tp_hc_cache) {
        ctx.tp_hc_cache = std::make_shared<TpHcCache>();
    }
    return *static_cast<TpHcCache*>(ctx.tp_hc_cache.get());
}

// Fast 4-core DDR BF16 zero-fill using 1 GDMA general descriptor per core.
void emit_ddr_zero_bf16_4core(MultiCoreCmdBuffer& cmd,
                              uint8_t ddr_tag,
                              uint64_t byte_off,
                              uint32_t n_elems) {
    if (n_elems == 0u) return;
    const uint32_t nc = cmd.num_cores();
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
        dg.dst_addr = make_tagged_addr(ddr_tag, byte_off + static_cast<uint64_t>(local_elem) * 2ULL);
        cmd.core(c).emit_dma_general(dg);
    }
}

// Pure-topology N-chip (N=2 or N=4) BF16 broadcast from Rank 0 to Ranks 1..N-1 over C2C.
// N=2 uses direct emit_c2c_broadcast_2chip; N=4 zeroes ranks 1..3 on-chip and runs
// emit_c2c_allreduce_bf16_nchip (x + 0 + 0 + 0 == x in BF16, zero extra ION, zero Host PCIe!).
void emit_c2c_broadcast_bf16_nchip(MultiCoreCmdBuffer& cmd,
                                   size_t n_ranks,
                                   uint32_t rank,
                                   C2cTopologyKind topo_kind,
                                   uint8_t ddr_tag,
                                   uint64_t byte_off,
                                   uint32_t n_elems,
                                   uint16_t& msg,
                                   uint32_t& c2c_seq,
                                   bool skip_start_barrier) {
    if (n_elems == 0u) return;
    if (n_ranks == 2u) {
        emit_c2c_broadcast_2chip(cmd, rank, ddr_tag, byte_off, n_elems * 2u, msg, c2c_seq, skip_start_barrier);
        return;
    }
    if (rank > 0u) {
        emit_ddr_zero_bf16_4core(cmd, ddr_tag, byte_off, n_elems);
    }
    // Always sync before CDMA so rank 1..N-1 GDMA zero-fills complete before reading DDR.
    emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, rank, topo_kind, ddr_tag, byte_off, byte_off,
                                  n_elems, msg, c2c_seq, /*skip_start_barrier=*/false);
}

// Fast 4-core tiled DDR BF16 -> DDR FP32 conversion (n_elems must be a multiple of kNpuNum=64).
void emit_ddr_bf16_to_f32_4core(MultiCoreCmdBuffer& cmd,
                                uint8_t src_tag,
                                uint64_t src_off,
                                uint8_t dst_tag,
                                uint64_t dst_off,
                                uint32_t n_elems,
                                uint16_t& msg) {
    if (n_elems == 0u) return;
    const uint32_t nc = cmd.num_cores();
    const uint32_t total_blocks = n_elems / kNpuNum;
    constexpr uint32_t kMaxTileBlocks = 2048u; // 12 KiB/lane (<< 256 KiB lane SRAM)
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
            const uint64_t elem_base = static_cast<uint64_t>(b) * kNpuNum;

            DmaTensorDesc ld;
            ld.stride_enable = 1;
            ld.src_data_format = DmaFormat::Bf16;
            ld.src_nsize = 1; ld.src_csize = kNpuNum; ld.src_hsize = 1; ld.src_wsize = static_cast<uint16_t>(cols);
            ld.src_nstride = kNpuNum * cols; ld.src_cstride = cols; ld.src_hstride = cols; ld.src_wstride = 1;
            ld.dst_nsize = 1; ld.dst_csize = kNpuNum; ld.dst_hsize = 1; ld.dst_wsize = static_cast<uint16_t>(cols);
            ld.dst_nstride = w_eu_bf16; ld.dst_cstride = w_eu_bf16; ld.dst_hstride = w_eu_bf16; ld.dst_wstride = 1;
            ld.src_addr = make_tagged_addr(src_tag, src_off + elem_base * 2ULL);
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
            sv.dst_addr = make_tagged_addr(dst_tag, dst_off + elem_base * 4ULL);
            st.emit_dma_tensor(sv);
        }
    }
    const uint16_t bm = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
    msg = static_cast<uint16_t>(0x18u + ((bm - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
    cmd.emit_all_cores_barrier(bm);
}

void emit_qsa_prep_tp(MultiCoreCmdBuffer& cmd, const MatchedLlmLayer& l, uint32_t M,
                      uint32_t hidden_size, uint32_t rotary_dim, uint64_t norm_off,
                      uint64_t qidx_off, uint64_t kraw_off, const RopeMaskLayout& rope,
                      BufferContext* wbuf, uint16_t& msg) {
    QsaIndexerPrepConfig qc;
    qc.M = M;
    qc.hidden_size = hidden_size;
    qc.idx_n_heads = l.qsa.idx_n_heads;
    qc.idx_head_dim = l.qsa.idx_head_dim;
    qc.rotary_dim = rotary_dim;
    qc.rope_interleaved = (l.qsa.rope.mode == GGML_ROPE_TYPE_NORMAL);
    qc.rms_eps = l.qsa.qk_norm_eps;
    qc.weights_are_bf16 = (l.qsa.index_q_proj->type == GGML_TYPE_BF16 &&
                           l.qsa.index_k_proj->type == GGML_TYPE_BF16);
    qc.tag_act = kTagActNeuron;
    qc.offset_input = norm_off;
    qc.offset_q_idx = qidx_off;
    qc.offset_k_raw = kraw_off;
    qc.tag_weights = kTagLayerWeights;
    if (qc.weights_are_bf16) {
        qc.offset_q_proj_w = wbuf->offset_of(l.qsa.index_q_proj);
        qc.offset_k_proj_w = wbuf->offset_of(l.qsa.index_k_proj);
    } else {
        BufferContext* tb = nullptr;
        RepackedTensorInfo mq, mk;
        if (!resolve_weight_meta(l.qsa.index_q_proj, tb, mq) ||
            !resolve_weight_meta(l.qsa.index_k_proj, tb, mk)) {
            throw std::runtime_error("cv84x6-tp-hc: missing indexer q/k proj meta");
        }
        qc.q_bits = mq.weight_bits;
        qc.q_sym_zp = mq.sym_zp_bf16;
        qc.k_bits = mk.weight_bits;
        qc.k_sym_zp = mk.sym_zp_bf16;
        qc.group_size = mq.group_size;
        qc.offset_q_proj_w = mq.w_offset;
        qc.offset_q_proj_q = mq.q_offset;
        qc.offset_k_proj_w = mk.w_offset;
        qc.offset_k_proj_q = mk.q_offset;
    }
    qc.offset_q_norm_w = wbuf->offset_of(l.qsa.index_q_norm);
    qc.tag_rope = kTagRopeMask;
    qc.offset_rope_cos = rope.cos_off;
    qc.offset_rope_sin = rope.sin_off;
    qc.emit_end_barrier = true;
    qc.base_msg_id = msg;
    emit_qsa_indexer_prep_4core(cmd, qc);
    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 3u) & 0x3Fu));
}

void prepare_qsa_pool_mask_rank0(BackendContext& sc0, const HcInputs& gr0, uint32_t M, uint32_t score_width) {
    const size_t score_bytes = static_cast<size_t>(M) * score_width * sizeof(float);
    std::vector<float> mask(static_cast<size_t>(M) * score_width, -1e9f);
    for (uint32_t m = 0; m < M; ++m) {
        const uint16_t* src = gr0.host_pool_mask_f16.data() + static_cast<size_t>(m) * gr0.n_pool;
        float* dst = mask.data() + static_cast<size_t>(m) * score_width;
        for (uint32_t p = 0; p < gr0.n_pool; ++p) {
            const float v = f16_to_f32(src[p]);
            if (std::isfinite(v)) dst[p] = std::max(v, -1e9f);
        }
    }
    sc0.ensure_ion(sc0.qsa_scores_ion, score_bytes);
    sc0.ensure_ion(sc0.qsa_mask_ion, score_bytes);
    if (sc0.opt_mmap_ion && sc0.qsa_mask_ion.is_mapped()) {
        std::memcpy(sc0.qsa_mask_ion.map(), mask.data(), score_bytes);
        sc0.qsa_mask_ion.flush(0, score_bytes);
    } else {
        sc0.qsa_mask_ion.upload(mask.data(), score_bytes, 0);
    }
}

constexpr uint8_t kTpQsaPoolTag = 17u;
constexpr uint8_t kTpQsaMaskTag = 18u;
constexpr uint8_t kTpQsaScoresTag = 22u;

void prepare_qsa_pool_keys_rank0(BackendContext& sc0, BareRuntime* rt0, const HcInputs& gr0,
                                 BackendContext::QsaIdxMirror& st, uint32_t score_width) {
    const size_t row_bytes = static_cast<size_t>(gr0.idx_head_dim) * sizeof(uint16_t);
    const size_t total_cells = static_cast<size_t>(gr0.max_seq) * gr0.n_kv_streams;

    // Delta-pack k_pool into st.kpool_packed_ion (copies only changed rows on M=1!)
    if (!st.kpool_packed_ion.valid() || st.kpool_packed_cap < score_width) {
        const uint32_t alloc_cap = align_up(std::max<uint32_t>(score_width, score_width * 2u), 256u);
        st.kpool_packed_ion = rt0->alloc_ion(static_cast<size_t>(alloc_cap) * row_bytes);
        st.last_pool_cells.clear();
        if (sc0.opt_mmap_ion) st.kpool_packed_ion.map();
        st.kpool_packed_cap = alloc_cap;
    }
    const auto dirty = detail::qsa_pool_update(
        st.last_pool_cells, gr0.host_pool_cells, gr0.host_new_pool_rep, score_width);
    if (dirty.begin < dirty.end) {
        const size_t offset = dirty.begin * row_bytes;
        const size_t bytes = (dirty.end - dirty.begin) * row_bytes;
        const bool mapped = sc0.opt_mmap_ion && st.kpool_packed_ion.is_mapped();
        std::vector<uint16_t> tmp(mapped ? 0u : (bytes / sizeof(uint16_t)), 0);
        auto* dst = mapped ? reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(st.kpool_packed_ion.map()) + offset)
                           : tmp.data();
        const auto copy_rows = [&](size_t pb, size_t pe) {
            for (size_t p = pb; p < pe; ++p) {
                uint16_t* out = dst + (p - dirty.begin) * gr0.idx_head_dim;
                const int32_t c = (p < gr0.n_pool) ? gr0.host_pool_cells[p] : -1;
                if (c >= 0 && static_cast<size_t>(c) < total_cells) {
                    std::memcpy(out, st.pooled_k_bf16.data() + static_cast<size_t>(c) * gr0.idx_head_dim, row_bytes);
                } else {
                    std::memset(out, 0, row_bytes);
                }
            }
        };
        if (dirty.end - dirty.begin < 128u) {
            copy_rows(dirty.begin, dirty.end);
        } else {
            g_thread_pool().parallel_for(dirty.end - dirty.begin, 64u, [&](size_t b, size_t e) {
                copy_rows(dirty.begin + b, dirty.begin + e);
            }, detail::WorkerPool::host_workers());
        }
        if (mapped) st.kpool_packed_ion.flush(offset, bytes);
        else st.kpool_packed_ion.upload(tmp.data(), bytes, offset);
        st.last_pool_cells = gr0.host_pool_cells;
    }
}

void emit_qsa_score_tp(MultiCoreCmdBuffer& scmd, uint32_t M, uint32_t score_width,
                       const HcInputs& gr0, uint64_t qidx_off,
                       uint8_t pool_tag, uint8_t mask_tag, uint8_t scores_tag,
                       uint16_t barrier_msg_id = 0x18) {
    QsaIndexerScoreConfig sc;
    sc.M = M;
    sc.n_pool = score_width;
    sc.group_heads = !env_flag("CV84X6_NO_IDX_GROUP");
    sc.idx_n_heads = gr0.idx_n_heads;
    sc.idx_head_dim = gr0.idx_head_dim;
    sc.tag_q_idx = kTagActNeuron;
    sc.offset_q_idx = qidx_off;
    sc.tag_k_pool = pool_tag;
    sc.offset_k_pool = 0;
    sc.tag_mask = mask_tag;
    sc.offset_pool_mask = 0;
    sc.tag_scores = scores_tag;
    sc.offset_scores = 0;
    sc.emit_end_barrier = true;
    sc.barrier_msg_id = barrier_msg_id;
    emit_qsa_indexer_score_4core(scmd, sc);
}

const float* run_qsa_score_rank0(BackendContext& sc0, BareRuntime* rt0, const HcInputs& gr0,
                                 const MatchedLlmLayer& l0, uint32_t M, uint32_t score_width,
                                 uint64_t qidx_off, bool already_joined, std::vector<float>& score_copy) {
    auto& st = sc0.qsa_idx_mirrors[l0.qsa.idx_cache];
    if (!already_joined) {
        prepare_qsa_pool_keys_rank0(sc0, rt0, gr0, st, score_width);
        constexpr uint8_t kPoolTag = 12u;
        constexpr uint8_t kMaskTag = 13u;
        constexpr uint8_t kScoresTag = 14u;
        const BackendContext::ScoreKey skey{M, score_width, gr0.idx_n_heads, gr0.idx_head_dim, qidx_off};
        auto prog = sc0.qsa_score_cmd_cache.find(skey);
        if (!prog) {
            MultiCoreCmdBuffer scmd(rt0->topology());
            emit_qsa_score_tp(scmd, M, score_width, gr0, qidx_off, kPoolTag, kMaskTag, kScoresTag);
            scmd.finalize();
            auto uploaded = std::make_shared<detail::StaticProgram>(
                detail::StaticProgram::upload(*rt0, scmd, sc0.opt_mmap_ion));
            const size_t pbytes = uploaded->storage.size();
            prog = sc0.qsa_score_cmd_cache.insert(skey, std::move(uploaded), pbytes);
        }

        MultiFullnetRequest sreq = prog->request;
        sreq.inputs = {
            {sc0.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
            {st.kpool_packed_ion.device_addr(), make_tagged_addr(kPoolTag, 0), 0},
            {sc0.qsa_mask_ion.device_addr(), make_tagged_addr(kMaskTag, 0), 0},
            {sc0.qsa_scores_ion.device_addr(), make_tagged_addr(kScoresTag, 0), 0},
        };
        rt0->launch_sync(sreq);
        sc0.stats.multi_fullnet_launches++;
    }

    const size_t score_elems = static_cast<size_t>(M) * score_width;
    const size_t score_bytes = score_elems * sizeof(float);
    if (sc0.opt_mmap_ion && sc0.qsa_scores_ion.is_mapped()) {
        sc0.qsa_scores_ion.invalidate(0, score_bytes);
        return static_cast<const float*>(sc0.qsa_scores_ion.map());
    }
    score_copy.resize(score_elems);
    sc0.qsa_scores_ion.download(score_copy.data(), score_bytes, 0);
    return score_copy.data();
}

void run_qsa_score_and_mask_rank0(BackendContext& sc0, BareRuntime* rt0, const HcInputs& gr0,
                                  const MatchedLlmLayer& l0, uint32_t M, uint32_t qsa_n_kv,
                                  uint32_t kv_bucket, uint32_t score_width, uint64_t qidx_off,
                                  float* dst_mask, bool already_joined = false) {
    std::vector<float> score_copy;
    const float* scores_ptr = run_qsa_score_rank0(sc0, rt0, gr0, l0, M, score_width, qidx_off,
                                                  already_joined, score_copy);

    // Build exact top-K dense mask over [M, kv_bucket] (packing compact [M, n_pool] if score_width > n_pool)
    std::vector<float> compact_scores;
    const float* sel_scores = scores_ptr;
    if (score_width != gr0.n_pool) {
        compact_scores.resize(static_cast<size_t>(M) * gr0.n_pool);
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(compact_scores.data() + static_cast<size_t>(m) * gr0.n_pool,
                        scores_ptr + static_cast<size_t>(m) * score_width,
                        static_cast<size_t>(gr0.n_pool) * sizeof(float));
        }
        sel_scores = compact_scores.data();
    }
    detail::qsa_dense_mask(g_thread_pool(), sel_scores, gr0.host_pool_idxs.data(),
                           gr0.host_tail_idxs.data(), M, gr0.n_pool, gr0.qsa_kpool,
                           gr0.qsa_top_k, qsa_n_kv, kv_bucket, dst_mask);
}

void build_qsa_dense_mask(const HcInputs& graph, const BackendContext& sc0,
                          uint32_t qsa_n_kv, uint32_t M, uint32_t kv_b, float* dst) {
    std::fill(dst, dst + static_cast<size_t>(M) * kv_b, -1e9f);
    if (graph.n_qsa_layers > 0) {
        const uint32_t col_limit = std::min(qsa_n_kv, kv_b);
        for (uint32_t m = 0; m < M; ++m) {
            float* row = dst + static_cast<size_t>(m) * kv_b;
            const uint16_t* pmrow = graph.host_pool_mask_f16.data() + static_cast<size_t>(m) * graph.n_pool;
            for (uint32_t p = 0; p < graph.n_pool; ++p) {
                if (f16_to_f32(pmrow[p]) > -1e4f) {
                    for (uint32_t j = 0; j < graph.qsa_kpool; ++j) {
                        const int32_t c = graph.host_pool_idxs[static_cast<size_t>(p) * graph.qsa_kpool + j];
                        if (c >= 0 && static_cast<uint32_t>(c) < col_limit) {
                            row[static_cast<uint32_t>(c)] = 0.0f;
                        }
                    }
                }
            }
            const int32_t* trow = graph.host_tail_idxs.data() + static_cast<size_t>(m) * (graph.qsa_kpool - 1u);
            for (uint32_t j = 0; j < graph.qsa_kpool - 1u; ++j) {
                const int32_t c = trow[j];
                if (c >= 0 && static_cast<uint32_t>(c) < col_limit) {
                    row[static_cast<uint32_t>(c)] = 0.0f;
                }
            }
        }
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t pos = static_cast<uint32_t>(sc0.host_kidxs_buf[m] % graph.max_seq);
            float* row = dst + static_cast<size_t>(m) * kv_b;
            for (uint32_t c = 0; c <= pos && c < kv_b; ++c) row[c] = 0.0f;
        }
    }
}

void emit_fa_wo_proj(MultiCoreCmdBuffer& cmd, const MatchedLlmLayer& l, uint32_t M,
                     uint32_t hidden_size, const NeuronLayout& nlayout, uint16_t& msg) {
    BufferContext* tb = nullptr;
    RepackedTensorInfo mo;
    if (!resolve_weight_meta(l.wo, tb, mo)) {
        throw std::runtime_error("cv84x6-tp-hc: missing FA wo meta");
    }
    Dq2MatMulConfig oc;
    oc.M = M;
    oc.K = l.n_heads * l.head_dim;
    oc.N = hidden_size;
    oc.group_size = mo.group_size;
    oc.weight_bits = mo.weight_bits;
    oc.sym_zp_bf16 = mo.sym_zp_bf16;
    oc.tag_input = kTagActNeuron;
    oc.offset_input = nlayout.attn_out;
    oc.tag_output = kTagActNeuron;
    oc.offset_output = nlayout.hidden;
    oc.tag_weight = kTagLayerWeights;
    oc.tag_scale_zp = kTagLayerWeights;
    oc.offset_weight = mo.w_offset;
    oc.offset_scale_zp = mo.q_offset;
    oc.emit_barriers = false;
    emit_dq2_matmul_4core(cmd, oc);
    cmd.emit_all_cores_barrier(msg);
    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
}

void emit_ple_layer_tp(MultiCoreCmdBuffer& cmd, const MatchedLlmGraph& rg, size_t idx, uint32_t M,
                       uint32_t ple_emb_dim, const NeuronLayout& nlayout, const Qwen4ScratchLayout& hc,
                       uint64_t q4_base, BufferContext* wbuf, const MoeAuxPack& aux,
                       const HcHistory& history, uint8_t ple_conv_tag, uint16_t& msg) {
    const auto& ple = rg.layers[idx].ple;
    PleLayerConfig pc;
    pc.M = M;
    pc.hidden_size = rg.hidden_size;
    pc.hc_mult = rg.hc_mult;
    pc.ple_emb_dim = ple_emb_dim;
    pc.conv_kernel = ple.conv_kernel;
    pc.conv_dilation = ple.conv_dilation;
    pc.rms_eps = ple.rms_eps;
    pc.n_seqs = history.gdn_n_seqs;
    pc.conv_state_slot_stride = history.ple_conv_slot_bytes;
    pc.kv_weights_are_bf16 = (ple.ple_key->type == GGML_TYPE_BF16);
    pc.tag_act = kTagActNeuron;
    pc.offset_ple_emb = q4_base + hc.ple_emb;
    pc.offset_res_hc = q4_base + hc.hc_res;
    pc.offset_key = q4_base + hc.hc_gate;
    pc.offset_value = nlayout.norm;
    pc.offset_conv_buf = q4_base + hc.ple_cbuf;
    pc.tag_weights = kTagLayerWeights;
    if (pc.kv_weights_are_bf16) {
        pc.offset_w_key = wbuf->offset_of(ple.ple_key);
        pc.offset_w_value = wbuf->offset_of(ple.ple_value);
    } else {
        BufferContext* tb = nullptr;
        RepackedTensorInfo mk, mv;
        if (!resolve_weight_meta(ple.ple_key, tb, mk) ||
            !resolve_weight_meta(ple.ple_value, tb, mv)) {
            throw std::runtime_error("cv84x6-tp-hc: missing ple_key/ple_value meta");
        }
        pc.key_bits = mk.weight_bits;
        pc.key_sym_zp = mk.sym_zp_bf16;
        pc.val_bits = mv.weight_bits;
        pc.val_sym_zp = mv.sym_zp_bf16;
        pc.group_size = mk.group_size;
        pc.offset_w_key = mk.w_offset;
        pc.offset_q_key = mk.q_offset;
        pc.offset_w_value = mv.w_offset;
        pc.offset_q_value = mv.q_offset;
    }
    pc.offset_norm_key = wbuf->offset_of(ple.ple_norm_key);
    pc.offset_norm_query = wbuf->offset_of(ple.ple_norm_query);
    pc.offset_norm_conv = wbuf->offset_of(ple.ple_norm_conv);
    pc.tag_conv_w = 13u;
    pc.offset_conv_w = aux.layers[idx].ple_conv_w_off;
    pc.tag_conv_state = ple_conv_tag;
    pc.offset_conv_state = 0;
    pc.emit_end_barrier = true;
    pc.base_msg_id = msg;
    emit_ple_layer_4core(cmd, pc);
    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 4u) & 0x3Fu));
}

PreparedLaunch make_prepared_launch(const MultiFullnetRequest& req) {
    PreparedLaunch pl;
    build_multi_fullnet_payload_into(req, pl.fullnet_payload);
    pl.num_cores = req.num_cores;
    pl.fullnet_per_core_sz = req.num_cores ? (pl.fullnet_payload.size() / req.num_cores) : 0;
    return pl;
}

void emit_ephemeral_tp(BackendContext& sc, BareRuntime* rt, MultiCoreCmdBuffer& cmd,
                       const std::vector<TensorBinding>& inputs, int pool_slot) {
    cmd.finalize();
    const uint32_t nc = rt->num_cores();
    MultiFullnetRequest& req = sc.launch_req;
    req.reset_keep_capacity();
    req.num_cores = nc;
    req.inputs = inputs;
    auto& bdc_pool = sc.moe_prefill_bdc[pool_slot];
    auto& gdma_pool = sc.moe_prefill_gdma[pool_slot];
    for (uint32_t c = 0; c < nc; ++c) {
        const size_t b_sz = cmd.core(c).bdc_size();
        const size_t g_sz = cmd.core(c).gdma_size();
        sc.ensure_ion(bdc_pool[c], std::max<size_t>(b_sz, 65536u));
        sc.ensure_ion(gdma_pool[c], std::max<size_t>(g_sz, 65536u));
        if (sc.opt_mmap_ion && bdc_pool[c].is_mapped() && gdma_pool[c].is_mapped()) {
            std::memcpy(bdc_pool[c].map(), cmd.core(c).bdc_data(), b_sz);
            std::memcpy(gdma_pool[c].map(), cmd.core(c).gdma_data(), g_sz);
            bdc_pool[c].flush(0, b_sz);
            gdma_pool[c].flush(0, g_sz);
        } else {
            bdc_pool[c].upload(cmd.core(c).bdc_data(), b_sz, 0);
            gdma_pool[c].upload(cmd.core(c).gdma_data(), g_sz, 0);
        }
        req.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
        req.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
        req.cmd_groups[c].push_back(CmdGroupDesc{
            static_cast<int32_t>(cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(b_sz),
            static_cast<uint32_t>(g_sz),
        });
    }
    rt->launch_sync(req);
    sc.stats.multi_fullnet_launches++;
}

void allreduce_hidden_tp(BackendContext& ctx, MultiDeviceGroup& group, uint64_t hidden_off, size_t n_elems) {
    const size_t n = ctx.multi_sub_ctxs.size();
    std::vector<IonBuffer*> bufs(n);
    std::vector<size_t> offs(n, static_cast<size_t>(hidden_off));
    for (size_t r = 0; r < n; ++r) {
        bufs[r] = &ctx.multi_sub_ctxs[r]->neuron_ion;
    }
    (void)group;
    ctx.multi_link.allreduce_bf16_sum(bufs.data(), offs.data(), n, n_elems);
}

struct TpHcRankState {
    BareRuntime* rt = nullptr;
    BufferContext* wbuf = nullptr;
    HcInputs graph{};
    HcHistory history{};
    const MoeAuxPack* aux = nullptr;
    uint64_t aux_base = 0;
    std::vector<detail::ExpertGatherView> views;
    bool gather_ok = false;
};

} // namespace

ggml_status execute_tp_hc(BackendContext& ctx,
                          MultiDeviceGroup& group,
                          const MatchedLlmGraph& g,
                          const std::vector<MatchedLlmGraph>& rank_g,
                          bool ffn_only) {
    const size_t n_ranks = ctx.multi_sub_ctxs.size();
    const size_t n_layers = g.layers.size();
    const uint32_t M = g.M;
    if (n_ranks < 2u || n_layers == 0 || M == 0) return GGML_STATUS_FAILED;
    const bool hc_prof_top = env_flag("CV84X6_MOE_PROFILE");
    const double hc_t_entry = hc_prof_top
                                  ? std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count()
                                  : 0.0;

    auto& tp_hc_cache = ensure_tp_hc_cache(ctx);
    std::vector<TpHcRankState> rs(n_ranks);

    // 1. Resolve weights, auxiliary packs, and host batch metadata across ranks
    bool setup_ok = true;
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        rs[r].rt = sc.dev_ctx->ensure_runtime();
        rs[r].wbuf = find_buffer(rank_g[r].layers[0].attn_norm_w->buffer);
        if (!rs[r].rt || !rs[r].wbuf || !rs[r].graph.resolve(rank_g[r], rs[r].wbuf)) {
            setup_ok = false;
            break;
        }
        rs[r].aux = &ensure_moe_aux_pack(rs[r].wbuf, *rs[r].rt, rank_g[r]);
        rs[r].aux_base = rs[r].aux->aux_ion.device_addr();
    }
    if (!setup_ok) {
        if (ctx.debug) std::fprintf(stderr, "[cv84x6-tp-hc] reject: setup_ok=0\n");
        return GGML_STATUS_FAILED;
    }

    auto& sc0 = *ctx.multi_sub_ctxs[0];
    if (!rs[0].graph.stage(sc0, rank_g[0])) {
        if (ctx.debug) std::fprintf(stderr, "[cv84x6-tp-hc] reject: graph.stage failed\n");
        return GGML_STATUS_FAILED;
    }
    for (size_t r = 1; r < n_ranks; ++r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        sync_host_batch_to_sub_ctx(sc0, sc);
        rs[r].graph.max_seq = rs[0].graph.max_seq;
        rs[r].graph.n_kv_streams = rs[0].graph.n_kv_streams;
        rs[r].graph.kv_stream_bytes =
            static_cast<uint64_t>(rs[r].graph.first_fa->n_kv_heads) * rs[r].graph.max_seq *
            rs[r].graph.first_fa->head_dim * 2ULL;
        rs[r].graph.n_pool = rs[0].graph.n_pool;
        rs[r].graph.n_new_pools = rs[0].graph.n_new_pools;
        rs[r].graph.host_idx_k_idxs = rs[0].graph.host_idx_k_idxs;
        rs[r].graph.host_pool_cells = rs[0].graph.host_pool_cells;
        rs[r].graph.host_pool_idxs = rs[0].graph.host_pool_idxs;
        rs[r].graph.host_pool_mask_f16 = rs[0].graph.host_pool_mask_f16;
        rs[r].graph.host_tail_idxs = rs[0].graph.host_tail_idxs;
        rs[r].graph.host_new_pool_idxs = rs[0].graph.host_new_pool_idxs;
        rs[r].graph.host_new_pool_rep = rs[0].graph.host_new_pool_rep;
        rs[r].graph.host_new_pool_pos = rs[0].graph.host_new_pool_pos;
    }

    // 2. Prepare GDN/PLE recurrent state shadows on every rank in parallel
    std::vector<uint8_t> hist_ok(n_ranks, 1u);
    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& st = rs[r];
        const auto& rg = rank_g[r];
        auto& h = st.history;
        h.gdn_conv4_layer_offs.resize(n_layers, 0ULL);
        if (st.graph.n_gdn_layers > 0) {
            h.gdn_n_seqs = st.graph.first_gdn->gdn_n_seqs;
            h.gdn_rs_head = st.graph.first_gdn->gdn_rs_head;
            const uint32_t gdn_n_rows =
                static_cast<uint32_t>(std::max<int64_t>(1, st.graph.first_gdn->gdn_ssm_states_all->ne[1]));
            h.gdn_rec_slot_bytes = static_cast<uint64_t>(st.graph.first_gdn->gdn_ssm_states_all->nb[1]);
            h.gdn_conv4_slot_bytes = align_up_sz(4ULL * st.graph.gdn_conv_dim * sizeof(float), 4096u);
            const size_t per_layer_conv4 = static_cast<size_t>(gdn_n_rows) * h.gdn_conv4_slot_bytes;
            const size_t total_conv4 = st.graph.n_gdn_layers * per_layer_conv4;
            if (h.gdn_rs_head + h.gdn_n_seqs > gdn_n_rows) {
                hist_ok[r] = 0u;
                return;
            }
            {
                std::lock_guard<std::mutex> lk(st.graph.rec_buf->mu);
                if (sc.opt_mmap_ion && !st.graph.rec_buf->ion.is_mapped()) {
                    st.graph.rec_buf->ion.map();
                }
                if (!st.graph.rec_buf->gdn_conv4_shadow.valid() ||
                    st.graph.rec_buf->gdn_conv4_shadow.size() < total_conv4) {
                    st.graph.rec_buf->gdn_conv4_shadow = st.rt->alloc_ion(total_conv4);
                    if (sc.opt_mmap_ion) st.graph.rec_buf->gdn_conv4_shadow.map();
                    st.graph.rec_buf->gdn_conv4_shadow.zero();
                } else if (sc.opt_mmap_ion && !st.graph.rec_buf->gdn_conv4_shadow.is_mapped()) {
                    st.graph.rec_buf->gdn_conv4_shadow.map();
                }
                h.gdn_conv4_base = st.graph.rec_buf->gdn_conv4_shadow.device_addr();
                size_t gi = 0;
                for (size_t i = 0; i < n_layers; ++i) {
                    if (!rg.layers[i].is_gdn) continue;
                    const auto& l = rg.layers[i];
                    const uint64_t off = gi * per_layer_conv4;
                    h.gdn_conv4_layer_offs[i] = off;
                    const uint64_t r_boff = st.graph.rec_buf->offset_of(l.gdn_conv_states_all);
                    st.graph.rec_buf->gdn_conv4_offsets[r_boff] = off;
                    if (st.graph.rec_buf->gdn_conv_layouts.find(r_boff) ==
                        st.graph.rec_buf->gdn_conv_layouts.end()) {
                        GdnConvTensorLayout gcl;
                        gcl.base_off = r_boff;
                        gcl.r_row_bytes = static_cast<uint64_t>(l.gdn_conv_states_all->nb[1]);
                        gcl.end_off = r_boff + static_cast<uint64_t>(gdn_n_rows) * gcl.r_row_bytes;
                        gcl.shadow_base_off = off;
                        gcl.shadow_slot_bytes = h.gdn_conv4_slot_bytes;
                        gcl.conv_dim = st.graph.gdn_conv_dim;
                        gcl.n_rows = gdn_n_rows;
                        st.graph.rec_buf->gdn_conv_layouts[r_boff] = gcl;
                    }
                    if (!env_flag("CV84X6_GDN_FP32_STATE")) {
                        const uint64_t s_boff = st.graph.rec_buf->offset_of(l.gdn_ssm_states_all);
                        if (st.graph.rec_buf->gdn_rec_layouts.find(s_boff) ==
                            st.graph.rec_buf->gdn_rec_layouts.end()) {
                            GdnRecTensorLayout grl;
                            grl.base_off = s_boff;
                            grl.r_row_bytes = h.gdn_rec_slot_bytes;
                            grl.end_off = s_boff + static_cast<uint64_t>(gdn_n_rows) * h.gdn_rec_slot_bytes;
                            grl.n_rows = gdn_n_rows;
                            st.graph.rec_buf->gdn_rec_layouts[s_boff] = grl;
                        }
                    }
                    ++gi;
                }
                if (st.graph.first_ple != nullptr) {
                    h.ple_conv_slot_bytes = align_up_sz(
                        static_cast<size_t>(st.graph.ple_hist) * rg.hc_mult * rg.hidden_size * sizeof(float), 4096u);
                    const size_t total_ple = static_cast<size_t>(gdn_n_rows) * h.ple_conv_slot_bytes;
                    if (!st.graph.rec_buf->ple_conv_shadow.valid() ||
                        st.graph.rec_buf->ple_conv_shadow.size() < total_ple) {
                        st.graph.rec_buf->ple_conv_shadow = st.rt->alloc_ion(total_ple);
                        if (sc.opt_mmap_ion) st.graph.rec_buf->ple_conv_shadow.map();
                        st.graph.rec_buf->ple_conv_shadow.zero();
                    }
                    h.ple_conv_base = st.graph.rec_buf->ple_conv_shadow.device_addr();
                    const uint64_t p_boff = st.graph.rec_buf->offset_of(st.graph.first_ple->ple.ple_conv_states_all);
                    if (st.graph.rec_buf->ple_conv_layouts.find(p_boff) ==
                        st.graph.rec_buf->ple_conv_layouts.end()) {
                        GdnConvTensorLayout pcl;
                        pcl.base_off = p_boff;
                        pcl.r_row_bytes = static_cast<uint64_t>(st.graph.first_ple->ple.ple_conv_states_all->nb[1]);
                        pcl.end_off = p_boff + static_cast<uint64_t>(gdn_n_rows) * pcl.r_row_bytes;
                        pcl.shadow_base_off = 0;
                        pcl.shadow_slot_bytes = h.ple_conv_slot_bytes;
                        pcl.conv_dim = rg.hc_mult * rg.hidden_size;
                        pcl.n_rows = gdn_n_rows;
                        st.graph.rec_buf->ple_conv_layouts[p_boff] = pcl;
                    }
                }
            }
            if (!sync_recurrent_states(sc, *st.rt, *st.graph.rec_buf, rg, *st.graph.first_gdn, gdn_n_rows,
                                       h.gdn_conv4_slot_bytes, false, h.ple_conv_slot_bytes)) {
                hist_ok[r] = 0u;
                return;
            }
        }
        h.gdn_conv4_run_base = h.gdn_conv4_base + static_cast<uint64_t>(h.gdn_rs_head) * h.gdn_conv4_slot_bytes;
        h.gdn_rec_run_base = (st.graph.rec_buf ? st.graph.rec_buf->base_addr : 0ULL) +
                             static_cast<uint64_t>(h.gdn_rs_head) * h.gdn_rec_slot_bytes;
        h.ple_conv_run_base = h.ple_conv_base + static_cast<uint64_t>(h.gdn_rs_head) * h.ple_conv_slot_bytes;
    });
    for (size_t r = 0; r < hist_ok.size(); ++r) {
        if (!hist_ok[r]) {
            if (ctx.debug) std::fprintf(stderr, "[cv84x6-tp-hc] reject: sync_recurrent_states failed rank=%zu\n", r);
            return GGML_STATUS_FAILED;
        }
    }

    // 3. Stage input token embeddings + PLE embeddings (using ION-resident PLE cache when available!)
    GgmlType embd_gt{};
    const bool use_fused_get_rows =
        ctx.opt_fused_get_rows && g.has_fused_get_rows &&
        g.tok_embd_weight != nullptr && g.tok_embd_ids != nullptr &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer)) &&
        g.tok_embd_weight->data != nullptr && ggml_is_contiguous(g.tok_embd_weight) &&
        map_ggml_embd_type(g.tok_embd_weight->type, embd_gt);

    ctx.host_bf16_in.resize(static_cast<size_t>(M) * g.hidden_size);
    if (use_fused_get_rows) {
        const int32_t* tok_ids_ptr = nullptr;
        if ((g.tok_embd_ids->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_ids->buffer)) &&
            g.tok_embd_ids->data != nullptr) {
            tok_ids_ptr = static_cast<const int32_t*>(g.tok_embd_ids->data);
        } else {
            ctx.host_tok_ids_buf.resize(M);
            if (!read_tensor_to_host(g.tok_embd_ids, ctx.host_tok_ids_buf.data(), M * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
            tok_ids_ptr = ctx.host_tok_ids_buf.data();
        }
        dequant_embd_rows_to_bf16(g.tok_embd_weight, embd_gt, tok_ids_ptr, M,
                                  g.hidden_size, g.tok_embd_scale, ctx.host_bf16_in.data());
        ctx.stats.fused_get_rows_hits++;
    } else {
        const size_t inp_elems = static_cast<size_t>(M) * g.hidden_size;
        if ((g.input_embd->buffer == nullptr || ggml_backend_buffer_is_host(g.input_embd->buffer)) &&
            g.input_embd->data != nullptr) {
            f32_to_bf16_vec(static_cast<const float*>(g.input_embd->data), ctx.host_bf16_in.data(), inp_elems);
        } else {
            ctx.host_f32_in.resize(inp_elems);
            if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);
        }
    }

    const uint32_t ple_emb_dim = g.has_ple ? g.ple_n_heads * g.ple_head_dim : 0u;
    std::vector<uint16_t> host_ple_bf16;
    if (g.has_ple && g.ple_table_w != nullptr && g.ple_rows_ids != nullptr) {
        GgmlType ple_gt{};
        if (!map_ggml_embd_type(g.ple_table_w->type, ple_gt) || g.ple_table_w->data == nullptr) {
            return GGML_STATUS_FAILED;
        }
        std::vector<int32_t> ple_rows(static_cast<size_t>(M) * g.ple_n_heads);
        if (!read_tensor_to_host(g.ple_rows_ids, ple_rows.data(), ple_rows.size() * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        host_ple_bf16.resize(static_cast<size_t>(M) * ple_emb_dim);
        if (g.ple_table_w->ne[0] != g.ple_head_dim) return GGML_STATUS_FAILED;
        if (tp_hc_cache.ple_ion.ensure_loaded(ctx, g.ple_table_w)) {
            tp_hc_cache.ple_ion.gather_rows(ple_gt, ple_rows.data(), static_cast<uint32_t>(ple_rows.size()),
                                            g.ple_head_dim, g.ple_table_scale, host_ple_bf16.data());
        } else {
            detail::gather_embedding_rows(g_thread_pool(), static_cast<const uint8_t*>(g.ple_table_w->data),
                                          g.ple_table_w->ne[1], g.ple_table_w->nb[1], ple_gt, ple_rows.data(),
                                          static_cast<uint32_t>(ple_rows.size()), g.ple_head_dim,
                                          g.ple_table_scale, host_ple_bf16.data(), !env_flag("CV84X6_NO_ROW_REUSE"));
        }
    }

    ctx.host_outids_buf.clear();
    if (g.inp_out_ids != nullptr && g.n_outputs != 0) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }
    bool outids_identity = (g.n_outputs == M);
    if (outids_identity && !ctx.host_outids_buf.empty()) {
        if (ctx.host_outids_buf.size() != M) {
            outids_identity = false;
        } else {
            for (uint32_t m = 0; m < M; ++m) {
                if (ctx.host_outids_buf[m] != static_cast<int32_t>(m)) {
                    outids_identity = false;
                    break;
                }
            }
        }
    }

    // 4. Visibility & QSA sparse threshold
    const auto& gr0 = rs[0].graph;
    const ggml_tensor* fa_kv_view = gr0.first_fa ? gr0.first_fa->k_cache_view : nullptr;
    const uint32_t qsa_n_kv =
        (fa_kv_view != nullptr && fa_kv_view->ne[1] > 0)
            ? std::min<uint32_t>(static_cast<uint32_t>(fa_kv_view->ne[1]), gr0.max_seq)
            : gr0.max_seq;
    const uint32_t strm0 = static_cast<uint32_t>(static_cast<uint64_t>(sc0.host_kidxs_buf[0]) / gr0.max_seq);
    bool all_same_stream = true;
    uint32_t max_active_col = 0;
    for (uint32_t m = 0; m < M; ++m) {
        const uint64_t cell = static_cast<uint64_t>(sc0.host_kidxs_buf[m]);
        if (static_cast<uint32_t>(cell / gr0.max_seq) != strm0) all_same_stream = false;
        max_active_col = std::max(max_active_col, static_cast<uint32_t>(cell % gr0.max_seq));
    }
    uint32_t max_visible_pools = 0;
    if (gr0.n_qsa_layers > 0) {
        std::vector<uint8_t> visited(M > 1u ? gr0.n_pool : 0u, 0u);
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t vis = 0;
            const uint16_t* pmrow = gr0.host_pool_mask_f16.data() + static_cast<size_t>(m) * gr0.n_pool;
            for (uint32_t p = 0; p < gr0.n_pool; ++p) {
                if (f16_to_f32(pmrow[p]) > -1e4f) {
                    ++vis;
                    if (!visited.empty()) {
                        if (visited[p]) continue;
                        visited[p] = 1;
                    }
                    for (uint32_t j = 0; j < gr0.qsa_kpool; ++j) {
                        const int32_t c = gr0.host_pool_idxs[static_cast<size_t>(p) * gr0.qsa_kpool + j];
                        if (c >= 0 && static_cast<uint32_t>(c) < qsa_n_kv) {
                            max_active_col = std::max(max_active_col, static_cast<uint32_t>(c));
                        }
                    }
                }
            }
            max_visible_pools = std::max(max_visible_pools, vis);
            const int32_t* trow = gr0.host_tail_idxs.data() + static_cast<size_t>(m) * (gr0.qsa_kpool - 1u);
            for (uint32_t j = 0; j < gr0.qsa_kpool - 1u; ++j) {
                const int32_t c = trow[j];
                if (c >= 0 && static_cast<uint32_t>(c) < qsa_n_kv) {
                    max_active_col = std::max(max_active_col, static_cast<uint32_t>(c));
                }
            }
        }
    }
    const uint32_t top_k_pools = (gr0.qsa_kpool > 0) ? (gr0.qsa_top_k / gr0.qsa_kpool) : 0u;
    const bool use_qsa_sparse = (gr0.n_qsa_layers > 0) && (max_visible_pools > top_k_pools);
    if (use_qsa_sparse && !all_same_stream) {
        if (ctx.debug) {
            std::fprintf(stderr, "[cv84x6-tp-hc] reject: use_qsa_sparse with multi-stream M=%u\n", M);
        }
        return GGML_STATUS_FAILED;
    }
    const uint32_t qsa_score_width = use_qsa_sparse ? align_up(gr0.n_pool, 64u) : 0u;

    const uint32_t kv_bucket = choose_kv_bucket(max_active_col + 1u, gr0.max_seq);
    const bool is_batched_decode =
        M >= 2u && M <= GqaAttentionConfig::kMaxTagStreams &&
        rs[0].history.gdn_n_seqs == M && g.hc_head.active && g.has_lm_head && outids_identity &&
        !env_flag("CV84X6_NO_BATCHED_1LAUNCH");
    const bool is_m1_decode =
        M == 1u && g.hc_head.active && g.has_lm_head && g.n_outputs == 1u && outids_identity;

    // Check hardware gather eligibility across all ranks (supports both lane-major sliced and strided!)
    bool all_gather_ok = (is_m1_decode || is_batched_decode) && !env_flag("CV84X6_MOE_HOST_ROUTE") &&
                         !env_flag("CV84X6_NO_HC_GATHER") && n_layers <= 64u &&
                         parse_moe_decode_mode() == MoeDecodeMode::ZeroBubble;
    if (all_gather_ok) {
        for (size_t r = 0; r < n_ranks && all_gather_ok; ++r) {
            rs[r].views.resize(n_layers);
            for (size_t i = 0; i < n_layers; ++i) {
                const auto& w = rs[r].graph.moe_w[i];
                const auto& m = rank_g[r].layers[i].moe;
                const uint32_t h = rank_g[r].hidden_size, n = m.ffn_exp_size;
                const bool all_sliced = w.gate_sliced.enabled() && w.up_sliced.enabled() && w.down_sliced.enabled();
                const bool any_sliced = w.gate_sliced.enabled() || w.up_sliced.enabled() || w.down_sliced.enabled();
                if (rs[r].aux->layers[i].has_exp_probs_b || m.gating_func != MoeGatingFunc::Softmax ||
                    m.norm_eps != 0 || m.clamp_min * m.n_experts > 0.5f || (any_sliced && !all_sliced)) {
                    all_gather_ok = false;
                    break;
                }
                if (all_sliced) {
                    rs[r].views[i].scale = 1u;
                    rs[r].views[i].projections = {{w.gate_sliced, w.up_sliced, w.down_sliced}};
                } else if (!detail::ExpertGatherView::plan({{
                               {n, h, w.gate_bits, w.gate_sym_zp, w.gate_w, w.gate_q, w.stride_gate},
                               {n, h, w.up_bits, w.up_sym_zp, w.up_w, w.up_q, w.stride_up},
                               {h, n, w.down_bits, w.down_sym_zp, w.down_w, w.down_q, w.stride_down}}},
                               m.n_experts, w.group_size, rs[r].views[i])) {
                    all_gather_ok = false;
                    break;
                }
            }
            rs[r].gather_ok = all_gather_ok;
        }
    }

    ctx.begin_logits_generation();

    // ========================================================================
    // Path A: Fused C2C=1 Decode (1-Launch dense, or QSA-segmented sparse!)
    // ========================================================================
    if (all_gather_ok && group.c2c_allreduce_ready() && (!use_qsa_sparse || !is_batched_decode)) {
        const bool is_batched = (M > 1u);
        const uint32_t p2_tn = static_cast<uint32_t>(std::max(16, env_int("CV84X6_MOE_P2_TN", 512)));
        const bool gdn_fp32 = env_flag("CV84X6_GDN_FP32_STATE");
        const bool want_c2c_bcast = (n_ranks == 2u || n_ranks == 4u) && !env_flag("CV84X6_NO_C2C_BCAST");
        const bool want_sharded_router = (n_ranks == 2u) && !is_batched && !env_flag("CV84X6_NO_SHARDED_ROUTER");
        const bool direct_archive = use_qsa_sparse && !is_batched && !env_flag("CV84X6_NO_QSA_DIRECT");
        const bool join_scores = use_qsa_sparse && !is_batched && !env_flag("CV84X6_NO_QSA_JOIN");
        const bool settled = join_scores && detail::qsa_pool_settled(gr0.host_pool_cells, gr0.host_new_pool_rep);
        const uint32_t qsa_sparse_kv_b = direct_archive
                                             ? align_up(gr0.qsa_top_k + gr0.qsa_kpool - 1u, 64u)
                                             : kv_bucket;
        const uint32_t eff_score_width = join_scores ? align_up(qsa_score_width, 2048u) : qsa_score_width;
        const uint32_t plan_kv_bucket = direct_archive ? qsa_sparse_kv_b : kv_bucket;
        const uint8_t ple_conv_tag = is_batched ? 20u : 16u;
        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(M) * 0x2545f4914f6cdd1dULL) ^
                                  (static_cast<uint64_t>(rs[0].history.gdn_n_seqs) << 36) ^
                                  (static_cast<uint64_t>(plan_kv_bucket) * 0x9e3779b97f4a7c15ULL) ^
                                  (static_cast<uint64_t>(p2_tn) << 44) ^
                                  (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 50) ^
                                  (static_cast<uint64_t>(want_c2c_bcast ? 1u : 0u) << 52) ^
                                  (static_cast<uint64_t>(want_sharded_router ? 1u : 0u) << 53) ^
                                  (static_cast<uint64_t>(use_qsa_sparse ? 1u : 0u) << 54) ^
                                  (static_cast<uint64_t>(direct_archive ? 1u : 0u) << 55) ^
                                  (static_cast<uint64_t>(join_scores ? 1u : 0u) << 56) ^
                                  (static_cast<uint64_t>(gdn_fp32 ? 1u : 0u) << 57) ^
                                  (static_cast<uint64_t>(join_scores ? eff_score_width : 0u) * 0xb4c2839be125e89bULL) ^
                                  (static_cast<uint64_t>(gr0.max_seq) * 0x94d049bb133111ebULL) ^
                                  0x54504843ULL;

        std::vector<TpHcRankPlan>* plans = nullptr;
        auto it = tp_hc_cache.c2c_plans.find(plan_key);
        if (it != tp_hc_cache.c2c_plans.end()) {
            plans = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (tp_hc_cache.c2c_plans.size() >= TpHcCache::kMaxPlans && !tp_hc_cache.c2c_lru.empty()) {
                uint64_t ev = tp_hc_cache.c2c_lru.front();
                tp_hc_cache.c2c_lru.pop_front();
                tp_hc_cache.c2c_plans.erase(ev);
            }
            std::vector<TpHcRankPlan> built(n_ranks);
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& rg = rank_g[r];
                auto& st = rs[r];
                auto& pl = built[r];
                pl.M = M;
                pl.kv_bucket = plan_kv_bucket;
                pl.qsa_sparse_kv_b = qsa_sparse_kv_b;
                pl.qsa_score_width = eff_score_width;
                pl.vocab_rank = rg.vocab_size;
                pl.ple_conv_tag = ple_conv_tag;
                pl.use_qsa_sparse = use_qsa_sparse;
                pl.direct_archive = direct_archive;
                pl.join_scores = join_scores;
                pl.neuron = plan_neuron_layout(
                    M, rg.hidden_size, st.graph.max_ffn_exp,
                    st.graph.n_heads ? st.graph.n_heads : 8u,
                    st.graph.n_kv_heads ? st.graph.n_kv_heads : 1u,
                    st.graph.head_dim ? st.graph.head_dim : 256u,
                    st.graph.any_attn_gate, st.graph.gdn_nk, st.graph.gdn_nv, st.graph.gdn_hd, false);
                pl.moe = plan_moe_scratch_layout(
                    M, rg.hidden_size, st.graph.max_ffn_exp, st.graph.max_top_k, st.graph.max_ffn_shexp, M >= 8u);
                pl.hc = plan_qwen4_scratch_layout(
                    M, rg.hidden_size, rg.hc_mult, rg.hc_low_rank,
                    ple_emb_dim, st.graph.ple_hist, st.history.gdn_n_seqs,
                    st.graph.idx_n_heads, st.graph.idx_head_dim);
                pl.moe_base = pl.neuron.total_bytes;
                pl.q4_base = pl.moe_base + pl.moe.total_bytes;
                pl.raw_base = align_up_sz(pl.q4_base + pl.hc.total_bytes, 64u);
                pl.raw_stride = align_up_sz(static_cast<size_t>(M) * st.graph.idx_head_dim * 2u, 64u);
                pl.guard_base = pl.raw_base + n_layers * pl.raw_stride;
                pl.route_score_bytes = align_up_sz(static_cast<size_t>(M) * st.graph.max_experts * sizeof(float), 64u);
                const size_t route_w_bytes = align_up_sz(static_cast<size_t>(M) * st.graph.max_top_k * kEuBytes, 64u);
                pl.guard_stride = pl.route_score_bytes + route_w_bytes;
                pl.guard_bytes = pl.guard_stride * n_layers;
                pl.rope = plan_rope_mask_layout(M, st.graph.rotary_dim, std::max<uint32_t>(64u, plan_kv_bucket));
                pl.rope_total_bytes = static_cast<size_t>(pl.rope.total_bytes);
                if (direct_archive) {
                    pl.qsa_indices_off = align_up_sz(
                        static_cast<size_t>(pl.rope.mask_off) + static_cast<size_t>(M) * qsa_sparse_kv_b * sizeof(float),
                        256u);
                    pl.rope_total_bytes = align_up_sz(
                        static_cast<size_t>(pl.qsa_indices_off) + static_cast<size_t>(qsa_sparse_kv_b) * sizeof(uint32_t),
                        256u);
                    pl.qsa_bcast_bytes = static_cast<uint32_t>(
                        pl.rope_total_bytes - static_cast<size_t>(pl.rope.mask_off));
                } else {
                    pl.qsa_bcast_bytes = M * plan_kv_bucket * static_cast<uint32_t>(sizeof(float));
                }

                MultiCoreCmdBuffer cmd(st.rt->topology());
                uint16_t msg = 0x18;
                uint32_t c2c_seq = 0;
                const uint32_t ar_elems = M * rg.hidden_size;
                auto next_m = [&]() {
                    uint16_t c = msg;
                    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
                    return c;
                };

                const size_t ple_b_plan = g.has_ple ? (static_cast<size_t>(M) * ple_emb_dim * sizeof(uint16_t)) : 0u;
                pl.c2c_bcast_inputs = want_c2c_bcast && (n_ranks == 2u) &&
                                      pl.rope_total_bytes <= 512u * 1024u &&
                                      (pl.rope_total_bytes & 1u) == 0u &&
                                      ple_b_plan <= 512u * 1024u;
                pl.c2c_bcast_bf16_only = want_c2c_bcast && (n_ranks == 4u) &&
                                         ple_b_plan <= 512u * 1024u;
                if (pl.c2c_bcast_inputs) {
                    emit_c2c_broadcast_2chip(cmd, static_cast<uint32_t>(r), kTagActNeuron,
                                             pl.neuron.hidden,
                                             M * rg.hidden_size * static_cast<uint32_t>(sizeof(uint16_t)),
                                             msg, c2c_seq, /*skip_start_barrier=*/true);
                    if (ple_b_plan > 0) {
                        emit_c2c_broadcast_2chip(cmd, static_cast<uint32_t>(r), kTagActNeuron,
                                                 pl.q4_base + pl.hc.ple_emb,
                                                 static_cast<uint32_t>(ple_b_plan),
                                                 msg, c2c_seq, /*skip_start_barrier=*/true);
                    }
                    emit_c2c_broadcast_2chip(cmd, static_cast<uint32_t>(r), kTagRopeMask,
                                             0ULL, static_cast<uint32_t>(pl.rope.total_bytes),
                                             msg, c2c_seq, /*skip_start_barrier=*/true);
                } else if (pl.c2c_bcast_bf16_only) {
                    emit_c2c_broadcast_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                  group.c2c_status().topology_kind,
                                                  kTagActNeuron, pl.neuron.hidden,
                                                  M * rg.hidden_size, msg, c2c_seq, /*skip_start_barrier=*/true);
                    if (ple_b_plan > 0) {
                        emit_c2c_broadcast_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                      group.c2c_status().topology_kind,
                                                      kTagActNeuron, pl.q4_base + pl.hc.ple_emb,
                                                      M * ple_emb_dim, msg, c2c_seq, /*skip_start_barrier=*/true);
                    }
                }

                // HcInit: hidden -> hc_res
                {
                    HcInitConfig ic;
                    ic.M = M;
                    ic.hidden_size = rg.hidden_size;
                    ic.hc_mult = rg.hc_mult;
                    ic.tag_input = kTagActNeuron;
                    ic.offset_input = pl.neuron.hidden;
                    ic.tag_output = kTagActNeuron;
                    ic.offset_output = pl.q4_base + pl.hc.hc_res;
                    ic.emit_end_barrier = true;
                    ic.barrier_msg_id = next_m();
                    emit_hc_init_4core(cmd, ic);
                }

                for (size_t i = 0; i < n_layers; ++i) {
                    const auto& l = rg.layers[i];
                    const auto& mw = st.graph.moe_w[i];
                    const bool skip_attn_norm = (i > 0u && !l.ple.active);

                    if (l.ple.active) {
                        emit_ple_layer_tp(cmd, rg, i, M, ple_emb_dim, pl.neuron, pl.hc, pl.q4_base,
                                          st.wbuf, *st.aux, st.history, ple_conv_tag, msg);
                    }

                    // 1. HcMix_attn -> neuron.norm, hc.hc_inj
                    {
                        HcMixConfig mc;
                        mc.M = M;
                        mc.has_inject = true;
                        mc.skip_grouped_rmsnorm = skip_attn_norm;
                        mc.tag_act = kTagActNeuron;
                        mc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
                        mc.offset_xn = pl.q4_base + pl.hc.hc_xn;
                        mc.offset_lo = pl.q4_base + pl.hc.hc_lo;
                        mc.offset_gate = pl.q4_base + pl.hc.hc_gate;
                        mc.offset_mixed = pl.neuron.norm;
                        mc.offset_inject = pl.q4_base + pl.hc.hc_inj;
                        mc.emit_end_barrier = true;
                        mc.base_msg_id = next_m();
                        bind_hc_mix_weights(l.hc_attn, st.wbuf, mc);
                        emit_hc_mix_4core(cmd, mc);
                        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));
                    }

                    // 2. Sharded Attention (GDN or FA + QSA k_raw + wo) -> partial neuron.hidden
                    if (l.is_gdn) {
                        emit_qwen4_gdn_attn_4core(cmd, l, M, rg.hidden_size, pl.neuron, st.wbuf, st.graph.rec_buf,
                                                  st.aux->layers[i], st.history.gdn_conv4_layer_offs[i],
                                                  st.history.gdn_n_seqs, st.history.gdn_conv4_slot_bytes,
                                                  st.history.gdn_rec_slot_bytes, msg);
                    } else {
                        const bool split_qsa_here = use_qsa_sparse && l.qsa.active;
                        if (l.qsa.active) {
                            if (split_qsa_here) {
                                if (r == 0u) {
                                    emit_qsa_prep_tp(cmd, l, M, rg.hidden_size, st.graph.rotary_dim,
                                                     pl.neuron.norm, pl.q4_base + pl.hc.qsa_qidx,
                                                     pl.q4_base + pl.hc.qsa_kraw, pl.rope, st.wbuf, msg);
                                }
                            } else if (r == 0u) {
                                const uint64_t raw_off = pl.raw_base + i * pl.raw_stride;
                                if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                                    Bf16MatMulConfig mk;
                                    mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                                    mk.tag_input = kTagActNeuron; mk.offset_input = pl.neuron.norm;
                                    mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                                    mk.tag_weight = kTagLayerWeights;
                                    mk.offset_weight = st.wbuf->offset_of(l.qsa.index_k_proj);
                                    mk.emit_barriers = false;
                                    emit_bf16_matmul_4core(cmd, mk);
                                } else {
                                    BufferContext* tb = nullptr;
                                    RepackedTensorInfo mk_m;
                                    if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                                        throw std::runtime_error("cv84x6-tp-hc: missing indexer k_proj meta");
                                    }
                                    Dq2MatMulConfig mk;
                                    mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                                    mk.group_size = mk_m.group_size; mk.weight_bits = mk_m.weight_bits;
                                    mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                                    mk.tag_input = kTagActNeuron; mk.offset_input = pl.neuron.norm;
                                    mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                                    mk.tag_weight = kTagLayerWeights; mk.tag_scale_zp = kTagLayerWeights;
                                    mk.offset_weight = mk_m.w_offset; mk.offset_scale_zp = mk_m.q_offset;
                                    mk.emit_barriers = false;
                                    emit_dq2_matmul_4core(cmd, mk);
                                }
                            }
                        }
                        emit_qwen4_fa_qkv_proj_4core(cmd, l, M, rg.hidden_size, pl.neuron, msg);
                        GqaAttentionConfig ac;
                        ac.M = M;
                        ac.kv_bucket = split_qsa_here ? 64u : kv_bucket;
                        ac.max_seq = st.graph.max_seq;
                        ac.n_heads = l.n_heads;
                        ac.n_kv_heads = l.n_kv_heads;
                        ac.head_dim = l.head_dim;
                        ac.rotary_dim = st.graph.rotary_dim;
                        ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                        ac.attn_scale = l.attn_scale;
                        ac.has_qk_norm = (l.q_norm_w != nullptr);
                        ac.attn_output_gate = l.attn_output_gate;
                        ac.rms_eps = l.qk_norm_eps;
                        ac.kv_write_only = split_qsa_here;
                        ac.tag_q = kTagActNeuron; ac.offset_q = pl.neuron.q;
                        ac.tag_k = kTagActNeuron; ac.offset_k = pl.neuron.k;
                        ac.tag_v = kTagActNeuron; ac.offset_v = pl.neuron.v;
                        ac.tag_out = kTagActNeuron; ac.offset_out = pl.neuron.attn_out;
                        ac.tag_qk_norm_w = kTagLayerWeights;
                        if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                        if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                        ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                        ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                        ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = st.graph.kv_buf->offset_of(l.k_cache);
                        ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = st.graph.kv_buf->offset_of(l.v_cache);
                        if (is_batched) {
                            ac.n_streams = M;
                            ac.per_stream_kv_read = true;
                            ac.per_token_kv_write = true;
                            for (uint32_t s = 0; s < M; ++s) {
                                ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                                ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                            }
                        }
                        ac.tag_rope_mask = kTagRopeMask;
                        ac.offset_rope_cos = pl.rope.cos_off;
                        ac.offset_rope_sin = pl.rope.sin_off;
                        ac.offset_attn_mask = pl.rope.mask_off;
                        ac.offset_splitk_scratch = pl.neuron.fa_splitk;
                        const bool use_splitk = !split_qsa_here && ac.can_shard_splitk(cmd.num_cores());
                        if (!split_qsa_here &&
                            (ac.can_shard_queries(cmd.num_cores()) || ac.can_shard_streams(cmd.num_cores()) || use_splitk)) {
                            ac.kv_ready_msg_id = next_m();
                        }
                        if (use_splitk) {
                            ac.splitk_ready_msg_id = next_m();
                        }
                        ac.emit_end_barrier = true;
                        ac.barrier_msg_id = next_m();
                        emit_gqa_attention_4core(cmd, ac);

                        if (split_qsa_here) {
                            // End current C2C segment here so Rank 0 can score QSA pools & write exact top-K mask!
                            // Build single-group joined variant (appending QSA score directly before finalize)
                            // so CDMA programs always stay strictly single-group!
                            if (join_scores && r == 0u) {
                                MultiCoreCmdBuffer jcmd = cmd;
                                emit_qsa_score_tp(jcmd, M, eff_score_width, st.graph,
                                                  pl.q4_base + pl.hc.qsa_qidx,
                                                  kTpQsaPoolTag, kTpQsaMaskTag, kTpQsaScoresTag,
                                                  next_m());
                                jcmd.finalize();
                                pl.fused_segs_joined.push_back(
                                    detail::StaticProgram::upload(*st.rt, jcmd, sc.opt_mmap_ion));
                            }
                            cmd.finalize();
                            pl.fused_segs.push_back(detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion));
                            pl.qsa_seg_layers.push_back(i);
                            cmd = MultiCoreCmdBuffer(st.rt->topology());
                            msg = 0x18;
                            c2c_seq = 0;
                            if (pl.c2c_bcast_inputs) {
                                emit_c2c_broadcast_2chip(cmd, static_cast<uint32_t>(r), kTagRopeMask,
                                                         pl.rope.mask_off,
                                                         pl.qsa_bcast_bytes,
                                                         msg, c2c_seq, /*skip_start_barrier=*/true);
                            }
                            ac.kv_bucket = plan_kv_bucket;
                            ac.kv_write_only = false;
                            ac.skip_kv_write = true;
                            if (direct_archive) {
                                ac.tag_kv_rows = kTagRopeMask;
                                ac.offset_kv_rows = pl.qsa_indices_off;
                            }
                            const bool sp_splitk = ac.can_shard_splitk(cmd.num_cores());
                            ac.kv_ready_msg_id = 0;
                            ac.splitk_ready_msg_id = sp_splitk ? next_m() : 0;
                            ac.emit_end_barrier = true;
                            ac.barrier_msg_id = next_m();
                            emit_gqa_attention_4core(cmd, ac);
                        }
                        emit_fa_wo_proj(cmd, l, M, rg.hidden_size, pl.neuron, msg);
                    }

                    // 3. Hardware C2C AllReduce after Attention (exact full attn output on all ranks!)
                    if (!ffn_only) {
                        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                      group.c2c_status().topology_kind, kTagActNeuron,
                                                      pl.neuron.hidden, pl.neuron.hidden,
                                                      ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
                        msg = 0x18;
                    }

                    // 4. HcCombine_attn + HcMix_ffn + Router Top-K (identical on both ranks!)
                    auto route = make_router_topk(rg, *st.aux, i, pl.neuron);
                    route.M = M;
                    route.index_scale = st.views[i].scale;
                    route.compensated_norm = true;
                    route.tag_scratch = kTagActNeuron;
                    route.offset_router_scores = pl.guard_base + i * pl.guard_stride;
                    route.offset_top_idx_eu = is_batched ? (pl.moe_base + pl.moe.packed_in)
                                                         : (pl.moe_base + pl.moe.top_idx_eu);
                    route.offset_top_w_eu = route.offset_router_scores + pl.route_score_bytes;
                    if (want_sharded_router) {
                        route.router_shard_count = 2u;
                        route.router_shard_rank = static_cast<uint32_t>(r);
                        route.router_c2c_seq = &c2c_seq;
                    }
                    const bool defer_router = !is_batched;
                    emit_qwen4_post_attn_to_router_4core(cmd, rg, i, M, pl.neuron, pl.hc, pl.q4_base,
                                                         st.wbuf, *st.aux, /*emit_wo=*/false, msg, &route,
                                                         defer_router);

                    // 5. Sharded MoE FFN (fuse_residual_add = false -> partial FFN in neuron.hidden!)
                    if (!is_batched) {
                        auto ffn = make_gather_ffn(rg, i, mw, pl.neuron, pl.moe, route, p2_tn, false);
                        const auto& proj = st.views[i].projections;
                        ffn.gate_sliced = proj[0];
                        ffn.up_sliced = proj[1];
                        ffn.down_sliced = proj[2];
                        emit_moe_routed_rows(cmd, route, ffn, msg);
                    } else {
                        if (mw.has_shared) {
                            auto sc_sh = shared_expert_config(rg, i, mw, M, pl.neuron, pl.moe);
                            sc_sh.apply_shared_gate_to_out = mw.has_shared_gate;
                            sc_sh.emit_start_barrier = false;
                            sc_sh.emit_end_barrier = true;
                            sc_sh.base_msg_id = msg;
                            emit_moe_shared_expert_prefill_4core(cmd, sc_sh);
                            msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 4u) & 0x3Fu));
                        }
                        auto base_ffn = make_gather_ffn(rg, i, mw, pl.neuron, pl.moe, route, p2_tn, mw.has_shared);
                        const auto& proj = st.views[i].projections;
                        base_ffn.gate_sliced = proj[0];
                        base_ffn.up_sliced = proj[1];
                        base_ffn.down_sliced = proj[2];
                        base_ffn.has_shared_expert = false;
                        base_ffn.has_shared_gate = false;
                        for (uint32_t row = 0; row < M; ++row) {
                            auto row_ffn = base_ffn;
                            const uint64_t act_off = static_cast<uint64_t>(row) * rg.hidden_size * sizeof(uint16_t);
                            const uint64_t r_off = static_cast<uint64_t>(row) * l.moe.top_k * kEuBytes;
                            row_ffn.offset_top_idx_eu = route.offset_top_idx_eu + r_off;
                            row_ffn.offset_top_w_eu = route.offset_top_w_eu + r_off;
                            row_ffn.offset_norm_x = pl.neuron.norm + act_off;
                            row_ffn.offset_hidden = mw.has_shared
                                                        ? (pl.moe_base + pl.moe.shexp_out + act_off)
                                                        : (pl.neuron.hidden + act_off);
                            row_ffn.offset_out = pl.neuron.hidden + act_off;
                            emit_moe_ffn_decode_onchip_4core(cmd, row_ffn, msg);
                        }
                    }

                    // 6. Hardware C2C AllReduce after MoE FFN (exact full FFN output on all ranks!)
                    emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                  group.c2c_status().topology_kind, kTagActNeuron,
                                                  pl.neuron.hidden, pl.neuron.hidden,
                                                  ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);

                    // 7. HcCombine_ffn (fused with next layer's HcMix_attn or HcHead RMSNorm!)
                    const bool has_next = (i + 1u < n_layers);
                    const bool next_has_ple = has_next && rg.layers[i + 1u].ple.active;
                    {
                        HcCombineConfig cc;
                        cc.M = M;
                        cc.hidden_size = rg.hidden_size;
                        cc.hc_mult = rg.hc_mult;
                        cc.tag_act = kTagActNeuron;
                        cc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
                        cc.offset_block_out = pl.neuron.hidden;
                        cc.offset_inject = pl.q4_base + pl.hc.hc_inj;
                        cc.offset_res_out = pl.q4_base + pl.hc.hc_res;
                        if (!next_has_ple) {
                            cc.fuse_next_rmsnorm = true;
                            cc.next_rms_eps = has_next ? rg.layers[i + 1u].hc_attn.rms_eps : rg.hc_head.rms_eps;
                            cc.tag_next_norm_w = kTagLayerWeights;
                            cc.offset_next_norm_w = st.wbuf->offset_of(
                                has_next ? rg.layers[i + 1u].hc_attn.w_norm : rg.hc_head.w_norm);
                            cc.offset_next_xn = pl.q4_base + pl.hc.hc_xn;
                        }
                        cc.emit_end_barrier = true;
                        cc.barrier_msg_id = next_m();
                        emit_hc_combine_4core(cmd, cc);
                    }
                }

                // 8. Final HcHead + Sharded LM Head -> logits_ion [M, vocab_rank]
                {
                    HcMixConfig hmc;
                    hmc.M = M;
                    hmc.has_inject = false;
                    hmc.skip_grouped_rmsnorm = true;
                    hmc.tag_act = kTagActNeuron;
                    hmc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
                    hmc.offset_xn = pl.q4_base + pl.hc.hc_xn;
                    hmc.offset_lo = pl.q4_base + pl.hc.hc_lo;
                    hmc.offset_gate = pl.q4_base + pl.hc.hc_gate;
                    hmc.offset_mixed = pl.neuron.norm;
                    hmc.emit_end_barrier = true;
                    hmc.base_msg_id = next_m();
                    bind_hc_mix_weights(rg.hc_head, st.wbuf, hmc);
                    emit_hc_mix_4core(cmd, hmc);

                    BufferContext* hb = nullptr;
                    RepackedTensorInfo hmeta;
                    if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
                        throw std::runtime_error("cv84x6-tp-hc: missing lm_head meta");
                    }
                    Dq2MatMulConfig lm;
                    lm.M = M;
                    lm.K = rg.hidden_size;
                    lm.N = rg.vocab_size;
                    lm.group_size = hmeta.group_size;
                    lm.weight_bits = hmeta.weight_bits;
                    lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
                    lm.tag_input = kTagActNeuron;
                    lm.offset_input = pl.neuron.norm;
                    lm.tag_output = kTagLogitsOut;
                    lm.offset_output = 0;
                    lm.tag_weight = kTagLayerWeights;
                    lm.tag_scale_zp = kTagLayerWeights;
                    lm.offset_weight = hmeta.w_offset;
                    lm.offset_scale_zp = hmeta.q_offset;
                    lm.emit_barriers = true;
                    lm.start_msg_id = 0x18;
                    emit_dq2_matmul_4core(cmd, lm);
                }

                cmd.finalize();
                pl.fused_segs.push_back(detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion));
            });
            auto ins = tp_hc_cache.c2c_plans.emplace(plan_key, std::move(built));
            tp_hc_cache.c2c_lru.push_back(plan_key);
            plans = &ins.first->second;
        }

        // Prepare RoPE cos/sin + dense mask (or QSA pool mask) once on Host
        const uint32_t half_R = gr0.rotary_dim / 2u;
        std::vector<float> hcos(static_cast<size_t>(M) * half_R);
        std::vector<float> hsin(static_cast<size_t>(M) * half_R);
        compute_ggml_rope_cos_sin_fast(sc0.llm_rope_table, sc0.host_pos_buf.data(), M, hcos.data(), hsin.data());
        std::vector<float> hmask(static_cast<size_t>(M) * plan_kv_bucket, -1e9f);
        if (use_qsa_sparse) {
            prepare_qsa_pool_mask_rank0(sc0, gr0, M, eff_score_width);
        } else {
            build_qsa_dense_mask(gr0, sc0, qsa_n_kv, M, plan_kv_bucket, hmask.data());
        }

        const size_t in_bytes = static_cast<size_t>(M) * g.hidden_size * sizeof(uint16_t);
        const size_t ple_bytes = host_ple_bf16.size() * sizeof(uint16_t);
        const size_t cs_bytes = hcos.size() * sizeof(float);
        const size_t mask_bytes = hmask.size() * sizeof(float);

        // Stage inputs + prepare segment PreparedLaunches (inline on M==1 to skip worker wakeup!)
        auto stage_rank = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            auto& pl = (*plans)[r];
            const size_t need_neu = pl.guard_base + pl.guard_bytes;
            const size_t need_rm = pl.rope_total_bytes;
            const size_t need_log = static_cast<size_t>(M) * pl.vocab_rank * sizeof(uint16_t);
            sc.ensure_ion(sc.neuron_ion, need_neu);
            sc.ensure_ion(sc.rope_mask_ion, need_rm);
            sc.ensure_ion(sc.logits_ion, need_log);
            if (pl.join_scores && r == 0u) {
                sc.ensure_ion(sc.qsa_scores_ion,
                              align_up_sz(static_cast<size_t>(M) * eff_score_width * sizeof(float), 4096u));
            }

            const bool skip_host_inputs = pl.c2c_bcast_inputs && (r > 0u);
            const bool skip_host_bf16 = skip_host_inputs || (pl.c2c_bcast_bf16_only && (r > 0u));
            if (!skip_host_bf16) {
                if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
                    auto* np = static_cast<uint8_t*>(sc.neuron_ion.map());
                    std::memcpy(np + pl.neuron.hidden, ctx.host_bf16_in.data(), in_bytes);
                    sc.neuron_ion.flush(static_cast<size_t>(pl.neuron.hidden), in_bytes);
                    if (ple_bytes > 0) {
                        std::memcpy(np + pl.q4_base + pl.hc.ple_emb, host_ple_bf16.data(), ple_bytes);
                        sc.neuron_ion.flush(static_cast<size_t>(pl.q4_base + pl.hc.ple_emb), ple_bytes);
                    }
                } else {
                    sc.neuron_ion.upload(ctx.host_bf16_in.data(), in_bytes, static_cast<size_t>(pl.neuron.hidden));
                    if (ple_bytes > 0) {
                        sc.neuron_ion.upload(host_ple_bf16.data(), ple_bytes, static_cast<size_t>(pl.q4_base + pl.hc.ple_emb));
                    }
                }
            }
            if (!skip_host_inputs) {
                if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
                    auto* rp = static_cast<uint8_t*>(sc.rope_mask_ion.map());
                    std::memcpy(rp + pl.rope.cos_off, hcos.data(), cs_bytes);
                    std::memcpy(rp + pl.rope.sin_off, hsin.data(), cs_bytes);
                    if (!use_qsa_sparse) {
                        std::memcpy(rp + pl.rope.mask_off, hmask.data(), mask_bytes);
                    }
                    const size_t lo = std::min({static_cast<size_t>(pl.rope.cos_off),
                                                static_cast<size_t>(pl.rope.sin_off),
                                                use_qsa_sparse ? static_cast<size_t>(pl.rope.cos_off)
                                                               : static_cast<size_t>(pl.rope.mask_off)});
                    const size_t hi = std::max({static_cast<size_t>(pl.rope.cos_off) + cs_bytes,
                                                static_cast<size_t>(pl.rope.sin_off) + cs_bytes,
                                                use_qsa_sparse ? (static_cast<size_t>(pl.rope.sin_off) + cs_bytes)
                                                               : (static_cast<size_t>(pl.rope.mask_off) + mask_bytes)});
                    sc.rope_mask_ion.flush(lo, hi - lo);
                } else {
                    const size_t lo = std::min({static_cast<size_t>(pl.rope.cos_off),
                                                static_cast<size_t>(pl.rope.sin_off),
                                                use_qsa_sparse ? static_cast<size_t>(pl.rope.cos_off)
                                                               : static_cast<size_t>(pl.rope.mask_off)});
                    const size_t hi = std::max({static_cast<size_t>(pl.rope.cos_off) + cs_bytes,
                                                static_cast<size_t>(pl.rope.sin_off) + cs_bytes,
                                                use_qsa_sparse ? (static_cast<size_t>(pl.rope.sin_off) + cs_bytes)
                                                               : (static_cast<size_t>(pl.rope.mask_off) + mask_bytes)});
                    if (hi - lo <= 65536u) {
                        std::vector<uint8_t> merged(hi - lo, 0);
                        std::memcpy(merged.data() + (pl.rope.cos_off - lo), hcos.data(), cs_bytes);
                        std::memcpy(merged.data() + (pl.rope.sin_off - lo), hsin.data(), cs_bytes);
                        if (!use_qsa_sparse) {
                            std::memcpy(merged.data() + (pl.rope.mask_off - lo), hmask.data(), mask_bytes);
                        }
                        sc.rope_mask_ion.upload(merged.data(), merged.size(), lo);
                    } else {
                        sc.rope_mask_ion.upload(hcos.data(), cs_bytes, static_cast<size_t>(pl.rope.cos_off));
                        sc.rope_mask_ion.upload(hsin.data(), cs_bytes, static_cast<size_t>(pl.rope.sin_off));
                        if (!use_qsa_sparse) {
                            sc.rope_mask_ion.upload(hmask.data(), mask_bytes, static_cast<size_t>(pl.rope.mask_off));
                        }
                    }
                }
            } // !skip_host_inputs

            // Build or reuse PreparedLaunches for every segment
            const uint64_t kv_stream_off = static_cast<uint64_t>(strm0) * st.graph.kv_stream_bytes;
            const uint64_t kv_pos0 = static_cast<uint64_t>(sc0.host_kidxs_buf[0] % st.graph.max_seq);
            const uint64_t kv_w_shift = kv_pos0 * st.graph.head_dim * 2ULL;

            uint64_t ahash = sc.neuron_ion.device_addr() ^
                             (st.wbuf->base_addr * 0x9e3779b97f4a7c15ULL) ^
                             (sc.rope_mask_ion.device_addr() * 0x517cc1b727220a95ULL) ^
                             (st.aux_base * 0x94d049bb133111ebULL) ^
                             (sc.logits_ion.device_addr() * 0xbf58476d1ce4e5b9ULL) ^
                             (st.history.gdn_conv4_run_base * 0x165667b19e3779f9ULL) ^
                             (st.history.gdn_rec_run_base * 0x2545f4914f6cdd1dULL) ^
                             (st.history.ple_conv_run_base * 0x6c62272e07bb0142ULL);
            if (pl.join_scores && r == 0u) {
                ahash ^= (sc.qsa_mask_ion.device_addr() * 0x369dea0f31a53f85ULL) ^
                         (sc.qsa_scores_ion.device_addr() * 0x27bb2ee687b0b0fdULL);
            }

            if (pl.prep_addrs_hash != ahash || pl.seg_preps.size() != pl.fused_segs.size()) {
                pl.seg_preps.clear();
                pl.seg_preps.reserve(pl.fused_segs.size());
                pl.seg_preps_joined.clear();
                pl.seg_pool_slot_idx.assign(pl.fused_segs.size(), -1);
                if (pl.join_scores && r == 0u) {
                    pl.seg_preps_joined.resize(pl.fused_segs.size());
                }
                for (size_t s = 0; s < pl.fused_segs.size(); ++s) {
                    MultiFullnetRequest req = pl.fused_segs[s].request;
                    req.inputs.clear();
                    req.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    req.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    req.inputs.push_back({sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
                    req.inputs.push_back({st.aux_base, make_tagged_addr(13u, 0), 0});
                    if (st.graph.n_gdn_layers > 0) {
                        req.inputs.push_back({st.history.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                        req.inputs.push_back({st.history.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
                    }
                    if (g.has_ple) {
                        req.inputs.push_back({st.history.ple_conv_run_base, make_tagged_addr(pl.ple_conv_tag, 0), 0});
                    }
                    req.inputs.push_back({sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
                    if (s == 0u) pl.fused_kv_r_idx = static_cast<int32_t>(req.inputs.size());
                    if (!is_batched) {
                        req.inputs.push_back({st.graph.kv_buf->base_addr + kv_stream_off, make_tagged_addr(kTagKvKRead, 0), 0});
                        req.inputs.push_back({st.graph.kv_buf->base_addr + kv_stream_off, make_tagged_addr(kTagKvVRead, 0), 0});
                        if (s == 0u) pl.fused_kv_w_idx = static_cast<int32_t>(req.inputs.size());
                        req.inputs.push_back({st.graph.kv_buf->base_addr + kv_stream_off + kv_w_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
                        req.inputs.push_back({st.graph.kv_buf->base_addr + kv_stream_off + kv_w_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
                        pl.n_kv_r_slots = 2u;
                        pl.n_kv_w_slots = 2u;
                    } else {
                        for (uint32_t st_i = 0; st_i < M; ++st_i) {
                            const uint64_t cell_s = static_cast<uint64_t>(sc0.host_kidxs_buf[st_i]);
                            const uint64_t s_off = (cell_s / st.graph.max_seq) * st.graph.kv_stream_bytes;
                            const uint64_t local_c = cell_s % st.graph.max_seq;
                            req.inputs.push_back({st.graph.kv_buf->base_addr + s_off,
                                                  make_tagged_addr(kMoeMultiKvReadTags[st_i], 0), 0});
                            req.inputs.push_back({st.graph.kv_buf->base_addr + s_off + local_c * st.graph.head_dim * 2ULL,
                                                  make_tagged_addr(kMoeMultiKvWriteTags[st_i], 0), 0});
                        }
                        if (s == 0u) pl.fused_kv_w_idx = pl.fused_kv_r_idx;
                        pl.n_kv_r_slots = 2u * M;
                        pl.n_kv_w_slots = 0u;
                    }
                    req.sccl = group.sccl_info(r);
                    if (pl.join_scores && r == 0u && s < pl.fused_segs_joined.size()) {
                        // Single-group joined variant with QSA score + pool/mask/scores tags (verified non-zero!)
                        MultiFullnetRequest jreq = pl.fused_segs_joined[s].request;
                        jreq.inputs = req.inputs;
                        jreq.sccl = req.sccl;
                        pl.seg_pool_slot_idx[s] = static_cast<int32_t>(jreq.inputs.size());
                        jreq.inputs.push_back({0ULL, make_tagged_addr(kTpQsaPoolTag, 0), 0});
                        jreq.inputs.push_back({sc.qsa_mask_ion.device_addr(), make_tagged_addr(kTpQsaMaskTag, 0), 0});
                        jreq.inputs.push_back({sc.qsa_scores_ion.device_addr(), make_tagged_addr(kTpQsaScoresTag, 0), 0});
                        pl.seg_preps_joined[s] = make_prepared_launch(jreq);
                    }
                    pl.seg_preps.push_back(make_prepared_launch(req));
                }
                pl.prep_addrs_hash = ahash;
            } else {
                auto patch_kv = [&](PreparedLaunch& sp) {
                    if (!is_batched) {
                        const uint64_t rb = st.graph.kv_buf->base_addr + kv_stream_off;
                        const uint64_t wb = rb + kv_w_shift;
                        sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_r_idx + 0), rb);
                        sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_r_idx + 1), rb);
                        sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_w_idx + 0), wb);
                        sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_w_idx + 1), wb);
                    } else {
                        for (uint32_t st_i = 0; st_i < M; ++st_i) {
                            const uint64_t cell_s = static_cast<uint64_t>(sc0.host_kidxs_buf[st_i]);
                            const uint64_t s_off = (cell_s / st.graph.max_seq) * st.graph.kv_stream_bytes;
                            const uint64_t local_c = cell_s % st.graph.max_seq;
                            const uint64_t rb = st.graph.kv_buf->base_addr + s_off;
                            const uint64_t wb = rb + local_c * st.graph.head_dim * 2ULL;
                            sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_r_idx) + 2u * st_i, rb);
                            sp.patch_input_addr(static_cast<size_t>(pl.fused_kv_r_idx) + 2u * st_i + 1u, wb);
                        }
                    }
                };
                for (size_t s = 0; s < pl.seg_preps.size(); ++s) {
                    patch_kv(pl.seg_preps[s]);
                    if (pl.join_scores && r == 0u && s < pl.qsa_seg_layers.size()) {
                        patch_kv(pl.seg_preps_joined[s]);
                    }
                }
            }
        };
        if (M == 1u) {
            for (size_t r = 0; r < n_ranks; ++r) stage_rank(r);
        } else {
            group.parallel_run(stage_rank);
        }

        auto& pl0 = (*plans)[0];
        const size_t n_segs = pl0.fused_segs.size();
        std::vector<uint16_t> seg_raw_key;
        std::vector<uint64_t> qsel_order;
        std::vector<uint32_t> qsel_cells;
        std::vector<uint32_t> qsel_indices;
        if (use_qsa_sparse) seg_raw_key.resize(static_cast<size_t>(M) * gr0.idx_head_dim);
        for (size_t s = 0; s < n_segs; ++s) {
            bool joined_s = false;
            if (pl0.join_scores && settled && s < pl0.qsa_seg_layers.size()) {
                const size_t qi = pl0.qsa_seg_layers[s];
                const auto& ql = rank_g[0].layers[qi];
                auto& qst = sc0.qsa_idx_mirrors[ql.qsa.idx_cache];
                const size_t total_cells_dim =
                    static_cast<size_t>(gr0.max_seq) * gr0.n_kv_streams * gr0.idx_head_dim;
                if (qst.pooled_k_bf16.size() == total_cells_dim && qst.raw_k_bf16.size() == total_cells_dim) {
                    prepare_qsa_pool_keys_rank0(sc0, rs[0].rt, gr0, qst, eff_score_width);
                    pl0.seg_preps_joined[s].patch_input_addr(
                        static_cast<size_t>(pl0.seg_pool_slot_idx[s]), qst.kpool_packed_ion.device_addr());
                    joined_s = true;
                }
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                const auto& prep = (r == 0u && joined_s) ? pl0.seg_preps_joined[s] : (*plans)[r].seg_preps[s];
                rs[r].rt->launch_async(prep);
                ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rs[r].rt->sync();
            }
            if (use_qsa_sparse && s < pl0.qsa_seg_layers.size()) {
                const size_t qi = pl0.qsa_seg_layers[s];
                const auto& ql = rank_g[0].layers[qi];
                const size_t kb = seg_raw_key.size() * sizeof(uint16_t);
                const size_t roff = static_cast<size_t>(pl0.q4_base + pl0.hc.qsa_kraw);
                if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                    sc0.neuron_ion.invalidate(roff, kb);
                    std::memcpy(seg_raw_key.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
                } else {
                    sc0.neuron_ion.download(seg_raw_key.data(), kb, roff);
                }
                update_qsa_idx_cache_layer(sc0, ql, M, gr0.max_seq, gr0.n_kv_streams,
                                           seg_raw_key.data(), gr0.host_idx_k_idxs.data(),
                                           gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                           gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);

                const bool m0 = sc0.opt_mmap_ion && sc0.rope_mask_ion.is_mapped();
                if (direct_archive) {
                    std::vector<float> score_copy;
                    const float* scores_ptr = run_qsa_score_rank0(
                        sc0, rs[0].rt, gr0, ql, M, eff_score_width,
                        pl0.q4_base + pl0.hc.qsa_qidx, joined_s, score_copy);
                    detail::select_qsa_single_row(
                        scores_ptr, gr0.host_pool_idxs.data(), gr0.host_tail_idxs.data(),
                        gr0.n_pool, gr0.qsa_kpool, gr0.qsa_top_k, qsa_n_kv, qsel_order, qsel_cells);
                    if (qsel_cells.size() > qsa_sparse_kv_b) {
                        throw std::logic_error("cv84x6-tp-hc: QSA selection exceeds sparse capacity");
                    }
                    const size_t n_sel = qsel_cells.size();
                    const size_t gmask_bytes = static_cast<size_t>(qsa_sparse_kv_b) * sizeof(float);
                    const size_t idx_bytes = static_cast<size_t>(qsa_sparse_kv_b) * sizeof(uint32_t);
                    qsel_indices.resize(qsa_sparse_kv_b);
                    detail::stripe_kv_rows(qsel_cells.data(), static_cast<uint32_t>(n_sel),
                                           qsa_sparse_kv_b, gr0.max_seq, qsel_indices.data());
                    if (m0) {
                        auto* base0 = static_cast<uint8_t*>(sc0.rope_mask_ion.map());
                        auto* mp0 = reinterpret_cast<float*>(base0 + pl0.rope.mask_off);
                        std::fill_n(mp0, n_sel, 0.0f);
                        std::fill_n(mp0 + n_sel, qsa_sparse_kv_b - n_sel, -1e9f);
                        std::memcpy(base0 + pl0.qsa_indices_off, qsel_indices.data(), idx_bytes);
                        sc0.rope_mask_ion.flush(static_cast<size_t>(pl0.rope.mask_off), pl0.qsa_bcast_bytes);
                    } else {
                        std::fill_n(hmask.data(), n_sel, 0.0f);
                        std::fill_n(hmask.data() + n_sel, qsa_sparse_kv_b - n_sel, -1e9f);
                        sc0.rope_mask_ion.upload(hmask.data(), gmask_bytes, static_cast<size_t>(pl0.rope.mask_off));
                        sc0.rope_mask_ion.upload(qsel_indices.data(), idx_bytes, static_cast<size_t>(pl0.qsa_indices_off));
                    }
                    if (!pl0.c2c_bcast_inputs) {
                        const void* src_m = m0 ? (static_cast<const uint8_t*>(sc0.rope_mask_ion.map()) + pl0.rope.mask_off)
                                               : reinterpret_cast<const uint8_t*>(hmask.data());
                        for (size_t r = 1; r < n_ranks; ++r) {
                            auto& scr = *ctx.multi_sub_ctxs[r];
                            const auto& plr = (*plans)[r];
                            scr.rope_mask_ion.upload(src_m, gmask_bytes, static_cast<size_t>(plr.rope.mask_off));
                            scr.rope_mask_ion.upload(qsel_indices.data(), idx_bytes,
                                                     static_cast<size_t>(plr.qsa_indices_off));
                        }
                    }
                } else {
                    // Dense-mask fallback (CV84X6_NO_QSA_DIRECT=1)
                    float* dst0 = m0 ? reinterpret_cast<float*>(
                                           static_cast<uint8_t*>(sc0.rope_mask_ion.map()) + pl0.rope.mask_off)
                                     : hmask.data();
                    run_qsa_score_and_mask_rank0(sc0, rs[0].rt, gr0, ql, M, qsa_n_kv, plan_kv_bucket,
                                                 eff_score_width, pl0.q4_base + pl0.hc.qsa_qidx, dst0, joined_s);
                    if (m0) {
                        sc0.rope_mask_ion.flush(static_cast<size_t>(pl0.rope.mask_off), mask_bytes);
                    } else {
                        sc0.rope_mask_ion.upload(hmask.data(), mask_bytes, static_cast<size_t>(pl0.rope.mask_off));
                    }
                    if (!pl0.c2c_bcast_inputs) {
                        const float* src_m = m0 ? dst0 : hmask.data();
                        for (size_t r = 1; r < n_ranks; ++r) {
                            auto& scr = *ctx.multi_sub_ctxs[r];
                            const auto& plr = (*plans)[r];
                            scr.rope_mask_ion.upload(src_m, mask_bytes, static_cast<size_t>(plr.rope.mask_off));
                        }
                    }
                }
            }
        }

        // Verify on-chip router guard + update Host QSA mirrors from Rank 0 (dense path)
        {
            if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                sc0.neuron_ion.invalidate(pl0.guard_base, pl0.guard_bytes);
                const auto* ptr = static_cast<const uint8_t*>(sc0.neuron_ion.map()) + pl0.guard_base;
                check_route_guard(rank_g[0], reinterpret_cast<const float*>(ptr),
                                  pl0.route_score_bytes, pl0.guard_stride);
            } else {
                std::vector<float> tmp(pl0.guard_bytes / sizeof(float));
                sc0.neuron_ion.download(tmp.data(), pl0.guard_bytes, pl0.guard_base);
                check_route_guard(rank_g[0], tmp.data(), pl0.route_score_bytes, pl0.guard_stride);
            }
            if (gr0.n_qsa_layers > 0 && !use_qsa_sparse) {
                std::vector<uint16_t> raw_key(static_cast<size_t>(M) * gr0.idx_head_dim);
                const size_t kb = raw_key.size() * sizeof(uint16_t);
                for (size_t i = 0; i < n_layers; ++i) {
                    const auto& ql = rank_g[0].layers[i];
                    if (ql.is_gdn || !ql.qsa.active) continue;
                    const size_t roff = pl0.raw_base + i * pl0.raw_stride;
                    if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                        sc0.neuron_ion.invalidate(roff, kb);
                        std::memcpy(raw_key.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
                    } else {
                        sc0.neuron_ion.download(raw_key.data(), kb, roff);
                    }
                    update_qsa_idx_cache_layer(sc0, ql, M, gr0.max_seq, gr0.n_kv_streams,
                                               raw_key.data(), gr0.host_idx_k_idxs.data(),
                                               gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                               gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);
                    sc0.qsa_idx_mirrors[ql.qsa.idx_cache].last_pool_cells.clear();
                }
            }
        }

        publish_tp_sharded_logits(ctx, group, g, M, (*plans)[0].vocab_rank, true);
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // ========================================================================
    // Path B: General TP Prefill (M > 1) and C2C=0 Decode (2 AllReduces/layer)
    // ========================================================================
    std::vector<NeuronLayout> nl(n_ranks);
    std::vector<MoeScratchLayout> ml(n_ranks);
    std::vector<Qwen4ScratchLayout> q4l(n_ranks);
    std::vector<RopeMaskLayout> rml(n_ranks);
    std::vector<uint64_t> moe_base(n_ranks), q4_base(n_ranks);

    // Build FA KV write runs from sc0.host_kidxs_buf
    std::vector<KvWriteRun> fa_runs;
    for (uint32_t m = 0; m < M;) {
        const uint64_t cell0 = static_cast<uint64_t>(sc0.host_kidxs_buf[m]);
        uint32_t len = 1u;
        while (m + len < M &&
               static_cast<uint64_t>(sc0.host_kidxs_buf[m + len]) == cell0 + len &&
               ((cell0 % gr0.max_seq) + len) < gr0.max_seq) {
            ++len;
        }
        fa_runs.push_back(KvWriteRun{m, len, cell0 % gr0.max_seq});
        m += len;
    }
    const bool linear_write = all_same_stream && fa_runs.size() == 1u &&
                              fa_runs[0].tok_start == 0u && fa_runs[0].tok_len == M;
    bool equal_ms = false;
    if (!all_same_stream && rs[0].history.gdn_n_seqs >= 2u &&
        rs[0].history.gdn_n_seqs <= GqaAttentionConfig::kMaxTagStreams &&
        (M % rs[0].history.gdn_n_seqs) == 0u) {
        const uint32_t n_tps = M / rs[0].history.gdn_n_seqs;
        equal_ms = true;
        for (uint32_t s = 0; s < rs[0].history.gdn_n_seqs && equal_ms; ++s) {
            const uint64_t c0 = static_cast<uint64_t>(sc0.host_kidxs_buf[s * n_tps]);
            if ((c0 % gr0.max_seq) + n_tps > gr0.max_seq) { equal_ms = false; break; }
            for (uint32_t t = 1u; t < n_tps; ++t) {
                if (static_cast<uint64_t>(sc0.host_kidxs_buf[s * n_tps + t]) != c0 + t) {
                    equal_ms = false; break;
                }
            }
        }
    }
    if (!all_same_stream && !equal_ms) {
        if (ctx.debug) std::fprintf(stderr, "[cv84x6-tp-hc] reject: non-equal multi-stream Path B M=%u\n", M);
        return GGML_STATUS_FAILED;
    }

    const bool use_c2c_prefill = (M > 1u) && (n_ranks == 2u || n_ranks == 4u) && group.c2c_allreduce_ready() &&
                                 (linear_write || equal_ms) && (!use_qsa_sparse || kv_bucket <= 16384u) &&
                                 !env_flag("CV84X6_NO_TP_C2C_PREFILL");
    const bool fa_causal_suffix =
        use_c2c_prefill && !use_qsa_sparse && linear_write &&
        is_qsa_dense_causal_suffix(gr0, sc0.host_kidxs_buf.data(), qsa_n_kv, M, kv_bucket,
                                   static_cast<uint32_t>(fa_runs[0].cell_offset));

    const uint32_t half_R = gr0.rotary_dim / 2u;
    std::vector<float> hcos(static_cast<size_t>(M) * half_R);
    std::vector<float> hsin(static_cast<size_t>(M) * half_R);
    compute_ggml_rope_cos_sin_fast(sc0.llm_rope_table, sc0.host_pos_buf.data(), M, hcos.data(), hsin.data());
    std::vector<float> hmask;
    if (use_qsa_sparse) {
        hmask.assign(static_cast<size_t>(M) * kv_bucket, -1e9f);
        prepare_qsa_pool_mask_rank0(sc0, gr0, M, qsa_score_width);
    } else if (fa_causal_suffix) {
        constexpr size_t kDiagFloats =
            static_cast<size_t>(GqaAttentionConfig::kMaskTile) * GqaAttentionConfig::kMaskTile;
        hmask.resize(kDiagFloats);
        detail::fill_diagonal_mask(hmask.data());
    } else {
        hmask.assign(static_cast<size_t>(M) * kv_bucket, -1e9f);
        build_qsa_dense_mask(gr0, sc0, qsa_n_kv, M, kv_bucket, hmask.data());
    }

    const size_t in_bytes = static_cast<size_t>(M) * g.hidden_size * sizeof(uint16_t);
    const size_t ple_bytes = host_ple_bf16.size() * sizeof(uint16_t);
    const size_t cs_bytes = hcos.size() * sizeof(float);
    const size_t mask_bytes = hmask.size() * sizeof(float);
    const uint64_t kv_w_shift_p = linear_write ? (fa_runs[0].cell_offset * gr0.head_dim * 2ULL) : 0ULL;
    const uint32_t ms_tps = equal_ms ? (M / rs[0].history.gdn_n_seqs) : 0u;
    const bool vec_s4 = (M >= 8u) && !env_flag("CV84X6_MOE_NO_VEC_SCATTER") && !env_flag("CV84X6_MOE_NO_BATCH_SCATTER");
    const bool cb_zb = !env_flag("CV84X6_MOE_NO_CB_ZB");

    // ========================================================================
    // Path B1: Cached Fused C2C=1 Prefill (Plan Cache + In-Graph C2C_AR +
    //          Fused HcCombine/HcMix + Rank-1 SharedExp + 3-Wave Shared-JIT!)
    // ========================================================================
    if (use_c2c_prefill) {
        const bool gdn_fp32_p = env_flag("CV84X6_GDN_FP32_STATE");
        const bool want_select_rows = (M >= 64u && g.hidden_size >= 1024u && !env_flag("CV84X6_MOE_NO_SELECT_ROWS"));
        const bool wave_split_en = !env_flag("CV84X6_MOE_NO_WAVE_SPLIT");
        const size_t wave_div = static_cast<size_t>(std::clamp(env_int("CV84X6_MOE_WAVE_DIV", 4), 2, 16));
        const bool want_prefill_c2c_bcast = !env_flag("CV84X6_NO_C2C_BCAST") && (n_ranks == 2u || n_ranks == 4u);
        const bool want_qsa_mask_c2c_bcast =
            want_prefill_c2c_bcast && use_qsa_sparse && ((static_cast<uint64_t>(M) * kv_bucket) % kNpuNum == 0u);
        const uint64_t pkey = g.structural_hash ^
                              (static_cast<uint64_t>(M) * 0x9e3779b97f4a7c15ULL) ^
                              (static_cast<uint64_t>(kv_bucket) * 0x517cc1b727220a95ULL) ^
                              (static_cast<uint64_t>(rs[0].history.gdn_n_seqs) << 36) ^
                              (static_cast<uint64_t>(gr0.max_seq) * 0x94d049bb133111ebULL) ^
                              (static_cast<uint64_t>(use_qsa_sparse ? 1u : 0u) << 52) ^
                              (static_cast<uint64_t>(equal_ms ? 1u : 0u) << 53) ^
                              (static_cast<uint64_t>(ffn_only ? 1u : 0u) << 54) ^
                              (static_cast<uint64_t>(gdn_fp32_p ? 1u : 0u) << 55) ^
                              (static_cast<uint64_t>(want_select_rows ? 1u : 0u) << 56) ^
                              (static_cast<uint64_t>(fa_causal_suffix ? 1u : 0u) << 57) ^
                              (static_cast<uint64_t>(want_prefill_c2c_bcast ? 1u : 0u) << 58) ^
                              (static_cast<uint64_t>(want_qsa_mask_c2c_bcast ? 1u : 0u) << 59) ^
                              0x54505134ULL;

        std::vector<TpHcPrefillRankPlan>* plans = nullptr;
        auto pit = tp_hc_cache.prefill_plans.find(pkey);
        if (pit != tp_hc_cache.prefill_plans.end()) {
            plans = &pit->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (tp_hc_cache.prefill_plans.size() >= TpHcCache::kMaxPlans && !tp_hc_cache.prefill_lru.empty()) {
                uint64_t ev = tp_hc_cache.prefill_lru.front();
                tp_hc_cache.prefill_lru.pop_front();
                tp_hc_cache.prefill_plans.erase(ev);
            }
            std::vector<TpHcPrefillRankPlan> built(n_ranks);
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                auto& st = rs[r];
                const auto& rg = rank_g[r];
                auto& pl = built[r];
                pl.M = M;
                pl.kv_bucket = kv_bucket;
                pl.max_experts = st.graph.max_experts;
                pl.use_qsa_sparse = use_qsa_sparse;
                pl.equal_ms = equal_ms;
                pl.n_streams = st.history.gdn_n_seqs;
                pl.neuron = plan_neuron_layout(
                    M, rg.hidden_size, st.graph.max_ffn_exp,
                    st.graph.n_heads ? st.graph.n_heads : 8u,
                    st.graph.n_kv_heads ? st.graph.n_kv_heads : 1u,
                    st.graph.head_dim ? st.graph.head_dim : 256u,
                    st.graph.any_attn_gate, st.graph.gdn_nk, st.graph.gdn_nv, st.graph.gdn_hd, false);
                pl.moe = plan_moe_scratch_layout(
                    M, rg.hidden_size, st.graph.max_ffn_exp, st.graph.max_top_k, st.graph.max_ffn_shexp, M >= 8u);
                pl.hc = plan_qwen4_scratch_layout(
                    M, rg.hidden_size, rg.hc_mult, rg.hc_low_rank,
                    ple_emb_dim, st.graph.ple_hist, st.history.gdn_n_seqs,
                    st.graph.idx_n_heads, st.graph.idx_head_dim);
                pl.moe_base = pl.neuron.total_bytes;
                pl.q4_base = pl.moe_base + pl.moe.total_bytes;
                pl.rope = plan_rope_mask_layout(M, st.graph.rotary_dim, std::max<uint32_t>(64u, kv_bucket),
                                                fa_causal_suffix);
                pl.c2c_bcast_inputs = want_prefill_c2c_bcast;
                pl.c2c_bcast_qsa_mask = want_qsa_mask_c2c_bcast;
                pl.rope_total_bytes = static_cast<size_t>(pl.rope.total_bytes);
                if (pl.c2c_bcast_qsa_mask) {
                    pl.qsa_mask_bf16_off = align_up_sz(pl.rope_total_bytes, 256u);
                    pl.rope_total_bytes = align_up_sz(
                        pl.qsa_mask_bf16_off + static_cast<size_t>(M) * kv_bucket * sizeof(uint16_t), 4096u);
                }
                pl.prefill_selection.assign(n_layers, 0u);
                if (want_select_rows) {
                    for (size_t i = 0; i < n_layers; ++i) {
                        const auto& moe = rg.layers[i].moe;
                        if ((moe.gating_func == MoeGatingFunc::Softmax || moe.gating_func == MoeGatingFunc::Sigmoid) &&
                            st.aux->layers[i].exp_probs_b_host.empty() && moe.top_k && moe.top_k <= 16u &&
                            moe.n_experts >= 64u && moe.n_experts <= 1024u) {
                            pl.prefill_selection[i] = moe.top_k;
                            pl.prefill_iota_off = align_up_sz(static_cast<size_t>(M) * pl.max_experts * 4u, 64u);
                        }
                    }
                }
                const uint32_t ar_elems = M * rg.hidden_size;

                // 1. HcInit cmd (+ optional 1x Rank-0 -> N-rank C2C broadcast of hidden & PLE embeddings!)
                {
                    MultiCoreCmdBuffer cmd(st.rt->topology());
                    uint16_t bmsg = 0x18;
                    uint32_t bc2c = 0;
                    if (pl.c2c_bcast_inputs) {
                        emit_c2c_broadcast_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                      group.c2c_status().topology_kind,
                                                      kTagActNeuron, pl.neuron.hidden,
                                                      M * rg.hidden_size, bmsg, bc2c,
                                                      /*skip_start_barrier=*/true);
                        if (g.has_ple && ple_emb_dim > 0u) {
                            emit_c2c_broadcast_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                          group.c2c_status().topology_kind,
                                                          kTagActNeuron, pl.q4_base + pl.hc.ple_emb,
                                                          M * ple_emb_dim, bmsg, bc2c,
                                                          /*skip_start_barrier=*/true);
                        }
                    }
                    HcInitConfig ic;
                    ic.M = M; ic.hidden_size = rg.hidden_size; ic.hc_mult = rg.hc_mult;
                    ic.tag_input = kTagActNeuron; ic.offset_input = pl.neuron.hidden;
                    ic.tag_output = kTagActNeuron; ic.offset_output = pl.q4_base + pl.hc.hc_res;
                    ic.emit_end_barrier = true; ic.barrier_msg_id = bmsg;
                    emit_hc_init_4core(cmd, ic);
                    cmd.finalize();
                    pl.hc_init_cmd = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                }

                // 2. Last C2C_AR_ffn + HcCombine_ffn cmd
                {
                    MultiCoreCmdBuffer cmd(st.rt->topology());
                    uint16_t msg = 0x18;
                    uint32_t c2c_seq = 0;
                    emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                  group.c2c_status().topology_kind, kTagActNeuron,
                                                  pl.neuron.hidden, pl.neuron.hidden,
                                                  ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
                    HcCombineConfig cc;
                    cc.M = M; cc.hidden_size = rg.hidden_size; cc.hc_mult = rg.hc_mult;
                    cc.tag_act = kTagActNeuron;
                    cc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
                    cc.offset_block_out = pl.neuron.hidden;
                    cc.offset_inject = pl.q4_base + pl.hc.hc_inj;
                    cc.offset_res_out = pl.q4_base + pl.hc.hc_res;
                    cc.fuse_next_rmsnorm = false;
                    cc.emit_end_barrier = true; cc.barrier_msg_id = msg++;
                    emit_hc_combine_4core(cmd, cc);
                    cmd.finalize();
                    pl.last_combine_cmd = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                }

                // 3. Optional PLE cmd (fuses C2C_AR_ffn_{i-1} + HcCombine_ffn_{i-1} when i > 0!)
                for (size_t i = 0; i < n_layers; ++i) {
                    if (!rg.layers[i].ple.active) continue;
                    pl.ple_layer_idx = i;
                    MultiCoreCmdBuffer cmd(st.rt->topology());
                    uint16_t pmsg = 0x18;
                    uint32_t c2c_seq = 0;
                    if (i > 0u) {
                        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                      group.c2c_status().topology_kind, kTagActNeuron,
                                                      pl.neuron.hidden, pl.neuron.hidden,
                                                      ar_elems, pmsg, c2c_seq, /*skip_start_barrier=*/true);
                        HcCombineConfig cc;
                        cc.M = M; cc.hidden_size = rg.hidden_size; cc.hc_mult = rg.hc_mult;
                        cc.tag_act = kTagActNeuron;
                        cc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
                        cc.offset_block_out = pl.neuron.hidden;
                        cc.offset_inject = pl.q4_base + pl.hc.hc_inj;
                        cc.offset_res_out = pl.q4_base + pl.hc.hc_res;
                        cc.fuse_next_rmsnorm = false;
                        cc.emit_end_barrier = true; cc.barrier_msg_id = pmsg++;
                        emit_hc_combine_4core(cmd, cc);
                    }
                    emit_ple_layer_tp(cmd, rg, i, M, ple_emb_dim, pl.neuron, pl.hc, pl.q4_base,
                                      st.wbuf, *st.aux, st.history, kTagGdnConvState, pmsg);
                    cmd.finalize();
                    pl.ple_cmd = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                    break;
                }

                // 4. Per-layer Attn (+ C2C_AR + PostAttn + Router_r0 / SharedExp_r1) + Rank-0 SharedExp cmds
                pl.attn_cmds.resize(n_layers);
                pl.qsa_pre_cmds.resize(n_layers);
                pl.qsa_post_cmds.resize(n_layers);
                pl.shexp_cmds.resize(n_layers);

                auto emit_prefix_c2c_hc = [&](MultiCoreCmdBuffer& cmd, size_t i, uint16_t& msg, uint32_t& c2c_seq) {
                    const auto& l = rg.layers[i];
                    const bool fuse_prev = (i > 0u && !l.ple.active);
                    if (fuse_prev) {
                        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                      group.c2c_status().topology_kind, kTagActNeuron,
                                                      pl.neuron.hidden, pl.neuron.hidden,
                                                      ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
                        HcCombineConfig cc;
                        cc.M = M; cc.hidden_size = rg.hidden_size; cc.hc_mult = rg.hc_mult;
                        cc.tag_act = kTagActNeuron;
                        cc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
                        cc.offset_block_out = pl.neuron.hidden;
                        cc.offset_inject = pl.q4_base + pl.hc.hc_inj;
                        cc.offset_res_out = pl.q4_base + pl.hc.hc_res;
                        cc.fuse_next_rmsnorm = true;
                        cc.next_rms_eps = l.hc_attn.rms_eps;
                        cc.tag_next_norm_w = kTagLayerWeights;
                        cc.offset_next_norm_w = st.wbuf->offset_of(l.hc_attn.w_norm);
                        cc.offset_next_xn = pl.q4_base + pl.hc.hc_xn;
                        cc.emit_end_barrier = true;
                        cc.barrier_msg_id = msg;
                        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
                        emit_hc_combine_4core(cmd, cc);
                    }
                    HcMixConfig mc;
                    mc.M = M; mc.has_inject = true; mc.skip_grouped_rmsnorm = fuse_prev;
                    mc.tag_act = kTagActNeuron;
                    mc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
                    mc.offset_xn = pl.q4_base + pl.hc.hc_xn;
                    mc.offset_lo = pl.q4_base + pl.hc.hc_lo;
                    mc.offset_gate = pl.q4_base + pl.hc.hc_gate;
                    mc.offset_mixed = pl.neuron.norm;
                    mc.offset_inject = pl.q4_base + pl.hc.hc_inj;
                    mc.emit_end_barrier = true;
                    mc.base_msg_id = msg;
                    bind_hc_mix_weights(l.hc_attn, st.wbuf, mc);
                    emit_hc_mix_4core(cmd, mc);
                    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 6u) & 0x3Fu));
                };

                auto emit_post_c2c_router_or_sh = [&](MultiCoreCmdBuffer& cmd, size_t i, uint16_t& msg, uint32_t& c2c_seq) {
                    const auto& mw = st.graph.moe_w[i];
                    if (!ffn_only) {
                        emit_c2c_allreduce_bf16_nchip(cmd, n_ranks, static_cast<uint32_t>(r),
                                                      group.c2c_status().topology_kind, kTagActNeuron,
                                                      pl.neuron.hidden, pl.neuron.hidden,
                                                      ar_elems, msg, c2c_seq, /*skip_start_barrier=*/true);
                        msg = 0x18;
                    }
                    const bool skip_rt = (r > 0u);
                    emit_qwen4_post_attn_to_router_4core(cmd, rg, i, M, pl.neuron, pl.hc, pl.q4_base,
                                                         st.wbuf, *st.aux, /*emit_wo=*/false, msg,
                                                         nullptr, skip_rt, pl.prefill_selection[i], pl.prefill_iota_off);
                    if (skip_rt && mw.has_shared) {
                        auto scfg = shared_expert_config(rg, i, mw, M, pl.neuron, pl.moe);
                        scfg.emit_start_barrier = false;
                        scfg.emit_end_barrier = true;
                        scfg.base_msg_id = msg;
                        emit_moe_shared_expert_prefill_4core(cmd, scfg);
                    }
                };

                for (size_t i = 0; i < n_layers; ++i) {
                    const auto& l = rg.layers[i];
                    const auto& mw = st.graph.moe_w[i];
                    if (l.is_gdn) {
                        MultiCoreCmdBuffer cmd(st.rt->topology());
                        uint16_t msg = 0x18;
                        uint32_t c2c_seq = 0;
                        emit_prefix_c2c_hc(cmd, i, msg, c2c_seq);
                        emit_qwen4_gdn_attn_4core(cmd, l, M, rg.hidden_size, pl.neuron, st.wbuf, st.graph.rec_buf,
                                                  st.aux->layers[i], st.history.gdn_conv4_layer_offs[i],
                                                  st.history.gdn_n_seqs, st.history.gdn_conv4_slot_bytes,
                                                  st.history.gdn_rec_slot_bytes, msg);
                        emit_post_c2c_router_or_sh(cmd, i, msg, c2c_seq);
                        cmd.finalize();
                        pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                    } else if (use_qsa_sparse && l.qsa.active) {
                        // Sparse QSA pre-score: [C2C_AR_ffn_{i-1} + HcCombine] + HcMix + [r==0: QsaPrep] + Qkv + KvWrite
                        {
                            MultiCoreCmdBuffer pcmd(st.rt->topology());
                            uint16_t msg = 0x18;
                            uint32_t c2c_seq = 0;
                            emit_prefix_c2c_hc(pcmd, i, msg, c2c_seq);
                            if (r == 0u) {
                                emit_qsa_prep_tp(pcmd, l, M, rg.hidden_size, st.graph.rotary_dim,
                                                 pl.neuron.norm, pl.q4_base + pl.hc.qsa_qidx,
                                                 pl.q4_base + pl.hc.qsa_kraw, pl.rope, st.wbuf, msg);
                            }
                            emit_qwen4_fa_qkv_proj_4core(pcmd, l, M, rg.hidden_size, pl.neuron, msg);
                            GqaAttentionConfig ac;
                            ac.M = M; ac.kv_bucket = 64u; ac.max_seq = st.graph.max_seq;
                            ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
                            ac.rotary_dim = st.graph.rotary_dim;
                            ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                            ac.attn_scale = l.attn_scale;
                            ac.has_qk_norm = (l.q_norm_w != nullptr);
                            ac.attn_output_gate = l.attn_output_gate;
                            ac.rms_eps = l.qk_norm_eps;
                            ac.kv_write_only = true;
                            ac.kv_write_runs = {KvWriteRun{0u, M, 0u}};
                            ac.tag_q = kTagActNeuron; ac.offset_q = pl.neuron.q;
                            ac.tag_k = kTagActNeuron; ac.offset_k = pl.neuron.k;
                            ac.tag_v = kTagActNeuron; ac.offset_v = pl.neuron.v;
                            ac.tag_out = kTagActNeuron; ac.offset_out = pl.neuron.attn_out;
                            ac.tag_qk_norm_w = kTagLayerWeights;
                            if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                            if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                            ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                            ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                            ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = st.graph.kv_buf->offset_of(l.k_cache);
                            ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = st.graph.kv_buf->offset_of(l.v_cache);
                            ac.tag_rope_mask = kTagRopeMask;
                            ac.offset_rope_cos = pl.rope.cos_off;
                            ac.offset_rope_sin = pl.rope.sin_off;
                            ac.offset_attn_mask = pl.rope.mask_off;
                            ac.emit_end_barrier = true;
                            ac.barrier_msg_id = msg;
                            emit_gqa_attention_4core(pcmd, ac);
                            pcmd.finalize();
                            pl.qsa_pre_cmds[i] = detail::StaticProgram::upload(*st.rt, pcmd, sc.opt_mmap_ion);
                        }
                        // Sparse QSA post-score: Masked GQA + Wo + C2C_AR_attn + PostAttn + Router_r0 / SharedExp_r1
                        {
                            MultiCoreCmdBuffer acmd(st.rt->topology());
                            uint16_t msg = 0x18;
                            uint32_t c2c_seq = 0;
                            if (pl.c2c_bcast_qsa_mask) {
                                emit_c2c_broadcast_bf16_nchip(acmd, n_ranks, static_cast<uint32_t>(r),
                                                              group.c2c_status().topology_kind,
                                                              kTagRopeMask, pl.qsa_mask_bf16_off,
                                                              M * kv_bucket, msg, c2c_seq,
                                                              /*skip_start_barrier=*/true);
                                emit_ddr_bf16_to_f32_4core(acmd, kTagRopeMask, pl.qsa_mask_bf16_off,
                                                           kTagRopeMask, pl.rope.mask_off,
                                                           M * kv_bucket, msg);
                            }
                            GqaAttentionConfig ac;
                            ac.M = M; ac.kv_bucket = kv_bucket; ac.max_seq = st.graph.max_seq;
                            ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
                            ac.rotary_dim = st.graph.rotary_dim;
                            ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                            ac.attn_scale = l.attn_scale;
                            ac.has_qk_norm = (l.q_norm_w != nullptr);
                            ac.attn_output_gate = l.attn_output_gate;
                            ac.rms_eps = l.qk_norm_eps;
                            ac.skip_kv_write = true;
                            ac.tag_q = kTagActNeuron; ac.offset_q = pl.neuron.q;
                            ac.tag_k = kTagActNeuron; ac.offset_k = pl.neuron.k;
                            ac.tag_v = kTagActNeuron; ac.offset_v = pl.neuron.v;
                            ac.tag_out = kTagActNeuron; ac.offset_out = pl.neuron.attn_out;
                            ac.tag_qk_norm_w = kTagLayerWeights;
                            if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                            if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                            ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                            ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                            ac.tag_rope_mask = kTagRopeMask;
                            ac.offset_rope_cos = pl.rope.cos_off;
                            ac.offset_rope_sin = pl.rope.sin_off;
                            ac.offset_attn_mask = pl.rope.mask_off;
                            ac.offset_splitk_scratch = pl.neuron.fa_splitk;
                            const bool use_splitk = ac.can_shard_splitk(acmd.num_cores());
                            if (use_splitk) ac.splitk_ready_msg_id = msg++;
                            ac.emit_end_barrier = true;
                            ac.barrier_msg_id = msg++;
                            emit_gqa_attention_4core(acmd, ac);
                            emit_fa_wo_proj(acmd, l, M, rg.hidden_size, pl.neuron, msg);
                            emit_post_c2c_router_or_sh(acmd, i, msg, c2c_seq);
                            acmd.finalize();
                            pl.qsa_post_cmds[i] = detail::StaticProgram::upload(*st.rt, acmd, sc.opt_mmap_ion);
                        }
                    } else {
                        // Dense FA layer
                        MultiCoreCmdBuffer cmd(st.rt->topology());
                        uint16_t msg = 0x18;
                        uint32_t c2c_seq = 0;
                        emit_prefix_c2c_hc(cmd, i, msg, c2c_seq);
                        if (l.qsa.active && r == 0u) {
                            const uint64_t raw_off = pl.q4_base + pl.hc.qsa_kraw;
                            if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                                Bf16MatMulConfig mk;
                                mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                                mk.tag_input = kTagActNeuron; mk.offset_input = pl.neuron.norm;
                                mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                                mk.tag_weight = kTagLayerWeights;
                                mk.offset_weight = st.wbuf->offset_of(l.qsa.index_k_proj);
                                mk.emit_barriers = false;
                                emit_bf16_matmul_4core(cmd, mk);
                            } else {
                                BufferContext* tb = nullptr;
                                RepackedTensorInfo mk_m;
                                if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                                    throw std::runtime_error("cv84x6-tp-hc: missing indexer k_proj meta");
                                }
                                Dq2MatMulConfig mk;
                                mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                                mk.group_size = mk_m.group_size; mk.weight_bits = mk_m.weight_bits;
                                mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                                mk.tag_input = kTagActNeuron; mk.offset_input = pl.neuron.norm;
                                mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                                mk.tag_weight = kTagLayerWeights; mk.tag_scale_zp = kTagLayerWeights;
                                mk.offset_weight = mk_m.w_offset; mk.offset_scale_zp = mk_m.q_offset;
                                mk.emit_barriers = false;
                                emit_dq2_matmul_4core(cmd, mk);
                            }
                        }
                        emit_qwen4_fa_qkv_proj_4core(cmd, l, M, rg.hidden_size, pl.neuron, msg);
                        GqaAttentionConfig ac;
                        ac.M = M; ac.kv_bucket = kv_bucket; ac.max_seq = st.graph.max_seq;
                        ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
                        ac.rotary_dim = st.graph.rotary_dim;
                        ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                        ac.attn_scale = l.attn_scale;
                        ac.has_qk_norm = (l.q_norm_w != nullptr);
                        ac.attn_output_gate = l.attn_output_gate;
                        ac.rms_eps = l.qk_norm_eps;
                        if (equal_ms) {
                            ac.n_streams = st.history.gdn_n_seqs;
                            ac.per_stream_kv_read = true;
                            ac.per_token_kv_write = true;
                            for (uint32_t s = 0; s < st.history.gdn_n_seqs; ++s) {
                                ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                                ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                            }
                        } else {
                            ac.kv_write_runs = {KvWriteRun{0u, M, 0u}};
                        }
                        ac.tag_q = kTagActNeuron; ac.offset_q = pl.neuron.q;
                        ac.tag_k = kTagActNeuron; ac.offset_k = pl.neuron.k;
                        ac.tag_v = kTagActNeuron; ac.offset_v = pl.neuron.v;
                        ac.tag_out = kTagActNeuron; ac.offset_out = pl.neuron.attn_out;
                        ac.tag_qk_norm_w = kTagLayerWeights;
                        if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                        if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                        ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                        ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                        ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = st.graph.kv_buf->offset_of(l.k_cache);
                        ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = st.graph.kv_buf->offset_of(l.v_cache);
                        ac.tag_rope_mask = kTagRopeMask;
                        ac.offset_rope_cos = pl.rope.cos_off;
                        ac.offset_rope_sin = pl.rope.sin_off;
                        ac.offset_attn_mask = pl.rope.mask_off;
                        ac.causal_suffix = fa_causal_suffix;
                        ac.diagonal_mask = pl.rope.diagonal_mask;
                        ac.offset_splitk_scratch = pl.neuron.fa_splitk;
                        const bool use_splitk = ac.can_shard_splitk(cmd.num_cores());
                        if (ac.can_shard_queries(cmd.num_cores()) || ac.can_shard_streams(cmd.num_cores()) || use_splitk) {
                            ac.kv_ready_msg_id = msg++;
                        }
                        if (use_splitk) ac.splitk_ready_msg_id = msg++;
                        ac.emit_end_barrier = true;
                        ac.barrier_msg_id = msg++;
                        emit_gqa_attention_4core(cmd, ac);
                        emit_fa_wo_proj(cmd, l, M, rg.hidden_size, pl.neuron, msg);
                        emit_post_c2c_router_or_sh(cmd, i, msg, c2c_seq);
                        cmd.finalize();
                        pl.attn_cmds[i] = detail::StaticProgram::upload(*st.rt, cmd, sc.opt_mmap_ion);
                    }

                    if (r == 0u && mw.has_shared) {
                        const auto scfg = shared_expert_config(rg, i, mw, M, pl.neuron, pl.moe);
                        MultiCoreCmdBuffer shc(st.rt->topology());
                        emit_moe_shared_expert_prefill_4core(shc, scfg);
                        shc.finalize();
                        pl.shexp_cmds[i] = detail::StaticProgram::upload(*st.rt, shc, sc.opt_mmap_ion);
                    }
                }
            });
            auto ins = tp_hc_cache.prefill_plans.emplace(pkey, std::move(built));
            tp_hc_cache.prefill_lru.push_back(pkey);
            plans = &ins.first->second;
        }

        const bool do_hc_prof = env_flag("CV84X6_MOE_PROFILE");
        const auto hc_now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        const double hc_t_stage0 = do_hc_prof ? hc_now_ms() : 0.0;
        const double hc_pre_ms = do_hc_prof ? (hc_t_stage0 - hc_t_entry) : 0.0;
        // Stage ION, WY constants, iota table, embeddings, RoPE/mask on both ranks in parallel
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& pl = (*plans)[r];
            sc.ensure_ion(sc.neuron_ion, pl.q4_base + pl.hc.total_bytes);
            sc.ensure_ion(sc.rope_mask_ion, pl.rope_total_bytes);
            if (r == 0u) {
                if (pl.prefill_iota_off) {
                    std::vector<uint32_t> iota(pl.max_experts);
                    for (uint32_t e = 0; e < iota.size(); ++e) iota[e] = e;
                    sc.ensure_ion(sc.router_ion, pl.prefill_iota_off + iota.size() * sizeof(uint32_t));
                    sc.router_ion.upload(iota.data(), iota.size() * sizeof(uint32_t), pl.prefill_iota_off);
                } else {
                    sc.ensure_ion(sc.router_ion, static_cast<size_t>(M) * pl.max_experts * sizeof(float));
                }
            }
            if (rank_g[r].has_lm_head && g.n_outputs > 0) {
                sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.n_outputs) * rank_g[r].vocab_size * sizeof(uint16_t));
            }
            if (st.graph.n_gdn_layers > 0 && (M / std::max<uint32_t>(1u, st.history.gdn_n_seqs)) > 8u) {
                detail::stage_gdn_wy_constants(
                    sc.cached_gdn_wy_bytes, pl.neuron.gdn_wy_const,
                    [&](const void* src, size_t bytes, uint64_t off) {
                        sc.neuron_ion.upload(src, bytes, static_cast<size_t>(off));
                    });
            }
            const bool skip_host_bf16 = pl.c2c_bcast_inputs && (r > 0u);
            if (!skip_host_bf16) {
                if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
                    auto* np = static_cast<uint8_t*>(sc.neuron_ion.map());
                    std::memcpy(np + pl.neuron.hidden, ctx.host_bf16_in.data(), in_bytes);
                    sc.neuron_ion.flush(static_cast<size_t>(pl.neuron.hidden), in_bytes);
                    if (ple_bytes > 0) {
                        std::memcpy(np + pl.q4_base + pl.hc.ple_emb, host_ple_bf16.data(), ple_bytes);
                        sc.neuron_ion.flush(static_cast<size_t>(pl.q4_base + pl.hc.ple_emb), ple_bytes);
                    }
                } else {
                    sc.neuron_ion.upload(ctx.host_bf16_in.data(), in_bytes, static_cast<size_t>(pl.neuron.hidden));
                    if (ple_bytes > 0) {
                        sc.neuron_ion.upload(host_ple_bf16.data(), ple_bytes, static_cast<size_t>(pl.q4_base + pl.hc.ple_emb));
                    }
                }
            }
            if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
                auto* rp = static_cast<uint8_t*>(sc.rope_mask_ion.map());
                std::memcpy(rp + pl.rope.cos_off, hcos.data(), cs_bytes);
                std::memcpy(rp + pl.rope.sin_off, hsin.data(), cs_bytes);
                if (!use_qsa_sparse) std::memcpy(rp + pl.rope.mask_off, hmask.data(), mask_bytes);
                const size_t lo = std::min({static_cast<size_t>(pl.rope.cos_off),
                                            static_cast<size_t>(pl.rope.sin_off),
                                            use_qsa_sparse ? static_cast<size_t>(pl.rope.cos_off)
                                                           : static_cast<size_t>(pl.rope.mask_off)});
                const size_t hi = std::max({static_cast<size_t>(pl.rope.cos_off) + cs_bytes,
                                            static_cast<size_t>(pl.rope.sin_off) + cs_bytes,
                                            use_qsa_sparse ? (static_cast<size_t>(pl.rope.sin_off) + cs_bytes)
                                                           : (static_cast<size_t>(pl.rope.mask_off) + mask_bytes)});
                sc.rope_mask_ion.flush(lo, hi - lo);
            } else {
                sc.rope_mask_ion.upload(hcos.data(), cs_bytes, static_cast<size_t>(pl.rope.cos_off));
                sc.rope_mask_ion.upload(hsin.data(), cs_bytes, static_cast<size_t>(pl.rope.sin_off));
                if (!use_qsa_sparse) {
                    sc.rope_mask_ion.upload(hmask.data(), mask_bytes, static_cast<size_t>(pl.rope.mask_off));
                }
            }
        });

        auto make_layer_inputs = [&](size_t r, bool with_kv, bool with_gdn, bool with_ple, bool with_router) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            std::vector<TensorBinding> in = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                {sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0},
                {st.aux_base, make_tagged_addr(13u, 0), 0},
            };
            if (with_router && r == 0u) {
                in.push_back({sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0});
            }
            if (with_gdn && st.graph.n_gdn_layers > 0) {
                in.push_back({st.history.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                in.push_back({st.history.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            }
            if (with_ple && g.has_ple) {
                in.push_back({st.history.ple_conv_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            }
            if (with_kv) {
                if (equal_ms) {
                    for (uint32_t s = 0; s < st.history.gdn_n_seqs; ++s) {
                        const uint64_t c0 = static_cast<uint64_t>(sc0.host_kidxs_buf[s * ms_tps]);
                        const uint64_t s_off = (c0 / st.graph.max_seq) * st.graph.kv_stream_bytes;
                        const uint64_t loc = c0 % st.graph.max_seq;
                        in.push_back({st.graph.kv_buf->base_addr + s_off,
                                      make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        in.push_back({st.graph.kv_buf->base_addr + s_off + loc * st.graph.head_dim * 2ULL,
                                      make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                    }
                } else {
                    const uint64_t kv_s_off = static_cast<uint64_t>(strm0) * st.graph.kv_stream_bytes;
                    in.push_back({st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvKRead, 0), 0});
                    in.push_back({st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvVRead, 0), 0});
                    in.push_back({st.graph.kv_buf->base_addr + kv_s_off + kv_w_shift_p, make_tagged_addr(kTagKvKWrite, 0), 0});
                    in.push_back({st.graph.kv_buf->base_addr + kv_s_off + kv_w_shift_p, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
            }
            return in;
        };

        auto is_sparse_fa = [&](size_t li) {
            return use_qsa_sparse && !rank_g[0].layers[li].is_gdn && rank_g[0].layers[li].qsa.active;
        };

        auto push_next_layer_attn = [&](size_t r, size_t next_i) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            if (next_i == pl.ple_layer_idx && pl.ple_cmd.storage.valid()) {
                MultiFullnetRequest preq;
                preq.inputs = make_layer_inputs(r, false, false, true, false);
                pl.ple_cmd.fill_request(preq);
                if (next_i > 0u) preq.sccl = group.sccl_info(r);
                rs[r].rt->launch_async(preq);
                sc.stats.multi_fullnet_launches++;
            }
            const bool is_g = rank_g[r].layers[next_i].is_gdn;
            MultiFullnetRequest req;
            if (is_sparse_fa(next_i)) {
                req.inputs = make_layer_inputs(r, true, false, false, false);
                pl.qsa_pre_cmds[next_i].fill_request(req);
                if (next_i > 0u && next_i != pl.ple_layer_idx) req.sccl = group.sccl_info(r);
            } else {
                req.inputs = make_layer_inputs(r, !is_g, is_g, false, true);
                pl.attn_cmds[next_i].fill_request(req);
                if ((next_i > 0u && next_i != pl.ple_layer_idx) || !ffn_only) req.sccl = group.sccl_info(r);
            }
            rs[r].rt->launch_async(req);
            sc.stats.multi_fullnet_launches++;
        };

        std::vector<uint16_t> k_raw_h;
        auto finish_sparse_fa_if_needed = [&](size_t li) {
            if (!is_sparse_fa(li)) return;
            // Both ranks ran qsa_pre_cmds[li]; sync both, score QSA on Rank 0, upload mask, launch qsa_post_cmds[li]!
            for (size_t r = 0; r < n_ranks; ++r) rs[r].rt->sync();
            const auto& ql = rank_g[0].layers[li];
            const auto& pl0 = (*plans)[0];
            k_raw_h.resize(static_cast<size_t>(M) * gr0.idx_head_dim);
            const size_t kb = k_raw_h.size() * sizeof(uint16_t);
            const size_t roff = static_cast<size_t>(pl0.q4_base + pl0.hc.qsa_kraw);
            if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                sc0.neuron_ion.invalidate(roff, kb);
                std::memcpy(k_raw_h.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
            } else {
                sc0.neuron_ion.download(k_raw_h.data(), kb, roff);
            }
            sc0.qsa_idx_mirrors[ql.qsa.idx_cache].last_pool_cells.clear();
            update_qsa_idx_cache_layer(sc0, ql, M, gr0.max_seq, gr0.n_kv_streams,
                                       k_raw_h.data(), gr0.host_idx_k_idxs.data(),
                                       gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                       gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);
            const bool m0 = sc0.opt_mmap_ion && sc0.rope_mask_ion.is_mapped();
            if (pl0.c2c_bcast_qsa_mask) {
                // Fast 1x Rank-0 BF16 mask upload (8x less Host PCIe on TP=4: 16 MiB vs 4x32 MiB!),
                // followed by on-chip C2C broadcast + 4-core BF16->FP32 expansion in qsa_post_cmds.
                run_qsa_score_and_mask_rank0(sc0, rs[0].rt, gr0, ql, M, qsa_n_kv, kv_bucket,
                                             qsa_score_width, pl0.q4_base + pl0.hc.qsa_qidx, hmask.data());
                const size_t mask_elems = static_cast<size_t>(M) * kv_bucket;
                const size_t mask_bf16_bytes = mask_elems * sizeof(uint16_t);
                if (m0) {
                    auto* dst_b = reinterpret_cast<uint16_t*>(
                        static_cast<uint8_t*>(sc0.rope_mask_ion.map()) + pl0.qsa_mask_bf16_off);
                    f32_to_bf16_vec(hmask.data(), dst_b, mask_elems);
                    sc0.rope_mask_ion.flush(static_cast<size_t>(pl0.qsa_mask_bf16_off), mask_bf16_bytes);
                } else {
                    std::vector<uint16_t> hmask_bf16(mask_elems);
                    f32_to_bf16_vec(hmask.data(), hmask_bf16.data(), mask_elems);
                    sc0.rope_mask_ion.upload(hmask_bf16.data(), mask_bf16_bytes,
                                             static_cast<size_t>(pl0.qsa_mask_bf16_off));
                }
            } else {
                float* mask_dst0 = m0 ? reinterpret_cast<float*>(
                                            static_cast<uint8_t*>(sc0.rope_mask_ion.map()) + pl0.rope.mask_off)
                                      : hmask.data();
                run_qsa_score_and_mask_rank0(sc0, rs[0].rt, gr0, ql, M, qsa_n_kv, kv_bucket,
                                             qsa_score_width, pl0.q4_base + pl0.hc.qsa_qidx, mask_dst0);
                group.parallel_run([&](size_t r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    const auto& pl = (*plans)[r];
                    if (r == 0u && m0) {
                        sc.rope_mask_ion.flush(static_cast<size_t>(pl.rope.mask_off), mask_bytes);
                    } else if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
                        std::memcpy(static_cast<uint8_t*>(sc.rope_mask_ion.map()) + pl.rope.mask_off,
                                    mask_dst0, mask_bytes);
                        sc.rope_mask_ion.flush(static_cast<size_t>(pl.rope.mask_off), mask_bytes);
                    } else {
                        sc.rope_mask_ion.upload(mask_dst0, mask_bytes, static_cast<size_t>(pl.rope.mask_off));
                    }
                });
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                const auto& pl = (*plans)[r];
                MultiFullnetRequest post_req;
                post_req.inputs = make_layer_inputs(r, true, false, false, true);
                pl.qsa_post_cmds[li].fill_request(post_req);
                if (pl.c2c_bcast_qsa_mask || !ffn_only) post_req.sccl = group.sccl_info(r);
                rs[r].rt->launch_async(post_req);
                sc.stats.multi_fullnet_launches++;
            }
            // Wait only for Rank 0 Router; peer ranks finish SharedExp_li in parallel with Host routing!
            rs[0].rt->sync();
        };

        const double hc_stage_ms = do_hc_prof ? (hc_now_ms() - hc_t_stage0) : 0.0;
        double hc_attn0_ms = 0.0, hc_qsa_ms = 0.0, hc_route_ms = 0.0;
        double hc_jit_ms = 0.0, hc_r1_ms = 0.0, hc_sync_ms = 0.0;
        uint32_t hc_shared_cnt = 0u, hc_wave3_cnt = 0u;
        // Kick off HcInit (+ optional C2C input/PLE bcast + PLE_0) + Layer 0 Attn across all ranks
        const double hc_ta0 = do_hc_prof ? hc_now_ms() : 0.0;
        for (size_t r = 0; r < n_ranks; ++r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& pl = (*plans)[r];
            MultiFullnetRequest hreq;
            hreq.inputs = {{sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
            pl.hc_init_cmd.fill_request(hreq);
            if (pl.c2c_bcast_inputs) hreq.sccl = group.sccl_info(r);
            rs[r].rt->launch_async(hreq);
            sc.stats.multi_fullnet_launches++;
            push_next_layer_attn(r, 0u);
        }
        if (is_sparse_fa(0u)) {
            finish_sparse_fa_if_needed(0u);
        } else {
            rs[0].rt->sync();
        }
        if (do_hc_prof) hc_attn0_ms += hc_now_ms() - hc_ta0;

        auto same_hc_moe_layout_all_ranks = [&](size_t li) -> bool {
            if (n_ranks < 2u || env_flag("CV84X6_NO_TP_SHARED_JIT")) return false;
            const auto& pl0 = (*plans)[0];
            const auto& m0 = rs[0].graph.moe_w[li];
            auto sl_eq = [](const MoeSlicedWeightLayout& a, const MoeSlicedWeightLayout& b) {
                return a.n_slices == b.n_slices && a.slice_n == b.slice_n && a.lane_major == b.lane_major &&
                       a.p0_kb == b.p0_kb && a.p1_kb == b.p1_kb &&
                       a.w0_base == b.w0_base && a.w0_slice_stride == b.w0_slice_stride && a.w0_exp_stride == b.w0_exp_stride &&
                       a.w1_base == b.w1_base && a.w1_slice_stride == b.w1_slice_stride && a.w1_exp_stride == b.w1_exp_stride &&
                       a.q_base == b.q_base && a.q_slice_stride == b.q_slice_stride && a.q_exp_stride == b.q_exp_stride;
            };
            for (size_t r = 1u; r < n_ranks; ++r) {
                const auto& plr = (*plans)[r];
                const auto& mr = rs[r].graph.moe_w[li];
                if (pl0.neuron.total_bytes != plr.neuron.total_bytes ||
                    pl0.neuron.norm != plr.neuron.norm ||
                    pl0.neuron.hidden != plr.neuron.hidden ||
                    pl0.moe_base != plr.moe_base ||
                    pl0.moe.total_bytes != plr.moe.total_bytes ||
                    pl0.moe.packed_in != plr.moe.packed_in ||
                    pl0.moe.packed_swiglu != plr.moe.packed_swiglu ||
                    pl0.moe.packed_out != plr.moe.packed_out ||
                    pl0.moe.shexp_out != plr.moe.shexp_out ||
                    pl0.moe.shexp_gate_f != plr.moe.shexp_gate_f) {
                    return false;
                }
                if (rank_g[0].layers[li].moe.ffn_exp_size != rank_g[r].layers[li].moe.ffn_exp_size ||
                    m0.group_size != mr.group_size ||
                    m0.gate_bits != mr.gate_bits || m0.up_bits != mr.up_bits || m0.down_bits != mr.down_bits ||
                    m0.gate_sym_zp != mr.gate_sym_zp || m0.up_sym_zp != mr.up_sym_zp || m0.down_sym_zp != mr.down_sym_zp ||
                    m0.gate_w != mr.gate_w || m0.gate_q != mr.gate_q || m0.stride_gate != mr.stride_gate ||
                    m0.up_w != mr.up_w || m0.up_q != mr.up_q || m0.stride_up != mr.stride_up ||
                    m0.down_w != mr.down_w || m0.down_q != mr.down_q || m0.stride_down != mr.stride_down ||
                    m0.has_shared != mr.has_shared || m0.has_shared_gate != mr.has_shared_gate ||
                    !sl_eq(m0.gate_sliced, mr.gate_sliced) ||
                    !sl_eq(m0.up_sliced, mr.up_sliced) ||
                    !sl_eq(m0.down_sliced, mr.down_sliced)) {
                    return false;
                }
            }
            return true;
        };

        auto build_hc_moe_pc = [&](size_t r, size_t li, const MoeRouteResult& route, bool upload_routes) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            const auto& rg = rank_g[r];
            const auto& pl = (*plans)[r];
            const auto& l = rg.layers[li];
            const auto& mw = rs[r].graph.moe_w[li];
            MoeFfnPrefillConfig pc;
            pc.M = M;
            pc.hidden_size = rg.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits; pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_bits = mw.up_bits; pc.up_sym_zp = mw.up_sym_zp;
            pc.down_bits = mw.down_bits; pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w; pc.base_gate_q = mw.gate_q; pc.stride_gate = mw.stride_gate;
            pc.base_up_w = mw.up_w; pc.base_up_q = mw.up_q; pc.stride_up = mw.stride_up;
            pc.base_down_w = mw.down_w; pc.base_down_q = mw.down_q; pc.stride_down = mw.stride_down;
            pc.gate_sliced = mw.gate_sliced;
            pc.up_sliced = mw.up_sliced;
            pc.down_sliced = mw.down_sliced;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits; pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_bits = mw.sh_up_bits; pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_bits = mw.sh_down_bits; pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w; pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w = mw.sh_up_w; pc.offset_shexp_up_q = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w; pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = pl.neuron.norm;
            pc.offset_hidden = pl.neuron.hidden;
            pc.offset_packed_in = pl.moe_base + pl.moe.packed_in;
            pc.offset_packed_swiglu = pl.moe_base + pl.moe.packed_swiglu;
            pc.offset_packed_out = pl.moe_base + pl.moe.packed_out;
            pc.offset_shexp_swiglu = pl.moe_base + pl.moe.shexp_swiglu;
            pc.offset_shexp_out = pl.moe_base + pl.moe.shexp_out;
            pc.offset_shexp_gate_f = pl.moe_base + pl.moe.shexp_gate_f;
            pc.emit_shared_expert = !(mw.has_shared && (r > 0u || pl.shexp_cmds[li].storage.valid()));
            pc.vectorize_scatter_64lane = vec_s4;
            pc.cross_bucket_zero_bubble = cb_zb;
            pc.fuse_residual_add = false;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;
            if (upload_routes && vec_s4) {
                upload_moe_routes(sc, route, pl.moe_base, pl.moe, pc);
            }
            return pc;
        };

        std::vector<MultiCoreCmdBuffer> rank_moe_cmds;
        rank_moe_cmds.reserve(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) rank_moe_cmds.emplace_back(rs[r].rt->topology());
        std::array<std::vector<uint8_t>, 3> shared_wave_pack_bufs;
        std::vector<float> rscores;

        for (size_t i = 0; i < n_layers; ++i) {
            const auto& l0 = rank_g[0].layers[i];
            const auto& pl0 = (*plans)[0];
            const auto& mw0 = rs[0].graph.moe_w[i];

            // 1. Launch static SharedExp_i on Rank 0 IMMEDIATELY (overlaps with QSA mirror + routing + Wave 0 JIT!)
            if (mw0.has_shared && pl0.shexp_cmds[i].storage.valid()) {
                MultiFullnetRequest sreq;
                sreq.inputs.push_back({sc0.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                sreq.inputs.push_back({rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                pl0.shexp_cmds[i].fill_request(sreq);
                rs[0].rt->launch_async(sreq);
                sc0.stats.multi_fullnet_launches++;
            }

            // 2. Update Host QSA mirror on dense FA layers (overlapped with SharedExp_i on NPU!)
            const double hc_tq0 = do_hc_prof ? hc_now_ms() : 0.0;
            if (!l0.is_gdn && l0.qsa.active && !use_qsa_sparse) {
                k_raw_h.resize(static_cast<size_t>(M) * gr0.idx_head_dim);
                const size_t kb = k_raw_h.size() * sizeof(uint16_t);
                const size_t roff = static_cast<size_t>(pl0.q4_base + pl0.hc.qsa_kraw);
                if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                    sc0.neuron_ion.invalidate(roff, kb);
                    std::memcpy(k_raw_h.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
                } else {
                    sc0.neuron_ion.download(k_raw_h.data(), kb, roff);
                }
                sc0.qsa_idx_mirrors[l0.qsa.idx_cache].last_pool_cells.clear();
                update_qsa_idx_cache_layer(sc0, l0, M, gr0.max_seq, gr0.n_kv_streams,
                                           k_raw_h.data(), gr0.host_idx_k_idxs.data(),
                                           gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                           gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);
            }
            if (do_hc_prof) hc_qsa_ms += hc_now_ms() - hc_tq0;

            // 3. Route once on Host from Rank 0 router output
            const double hc_tr0 = do_hc_prof ? hc_now_ms() : 0.0;
            const uint32_t select_k = pl0.prefill_selection[i];
            const size_t sc_cnt = static_cast<size_t>(M) * (select_k ? (2u * select_k + 1u) : l0.moe.n_experts);
            const size_t rb = sc_cnt * sizeof(float);
            const float* scores_ptr = nullptr;
            if (sc0.opt_mmap_ion && sc0.router_ion.is_mapped()) {
                sc0.router_ion.invalidate(0, rb);
                scores_ptr = static_cast<const float*>(sc0.router_ion.map());
            } else {
                rscores.resize(sc_cnt);
                sc0.router_ion.download(rscores.data(), rb, 0);
                scores_ptr = rscores.data();
            }
            MoeRoutingParams rp;
            rp.n_experts = l0.moe.n_experts;
            rp.top_k = l0.moe.top_k;
            rp.gating_func = l0.moe.gating_func;
            rp.normalize_weights = l0.moe.normalize_weights;
            rp.norm_eps = l0.moe.norm_eps;
            rp.clamp_min = l0.moe.clamp_min;
            rp.weights_scale = l0.moe.weights_scale;
            const bool probs_on_npu = (rp.gating_func == MoeGatingFunc::Softmax ||
                                       rp.gating_func == MoeGatingFunc::Sigmoid);
            const float* bias_p = rs[0].aux->layers[i].exp_probs_b_host.empty()
                                      ? nullptr
                                      : rs[0].aux->layers[i].exp_probs_b_host.data();
            const MoeRouteResult route = select_k
                                             ? moe_route_selected(scores_ptr, M, rp, 2048u)
                                             : moe_route_tokens(scores_ptr, M, rp, probs_on_npu, bias_p, 2048u);
            if (do_hc_prof) hc_route_ms += hc_now_ms() - hc_tr0;

            // 4. Sharded MoE FFN (Single-Compile N-Rank Shared-JIT 3-Wave + zero-contention pack/DMA + TPU FIFO tail!)
            const bool do_wave_split = wave_split_en && (route.buckets.size() >= 16u);
            const bool do_3wave = do_wave_split && (route.buckets.size() >= 24u) && !env_flag("CV84X6_NO_TP_3WAVE");
            const bool r0_mmap_cmd = sc0.opt_mmap_ion && !env_flag("CV84X6_MOE_NO_MMAP_CMD");
            const bool shared_jit = same_hc_moe_layout_all_ranks(i);
            if (do_hc_prof) {
                if (shared_jit) ++hc_shared_cnt;
                if (do_3wave) ++hc_wave3_cnt;
            }
            const uint32_t nc = rs[0].rt->num_cores();

            auto push_tail_for_rank = [&](size_t r) {
                if (i + 1u < n_layers) {
                    push_next_layer_attn(r, i + 1u);
                } else {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    const auto& pl = (*plans)[r];
                    MultiFullnetRequest lreq;
                    lreq.inputs = {{sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
                    pl.last_combine_cmd.fill_request(lreq);
                    lreq.sccl = group.sccl_info(r);
                    rs[r].rt->launch_async(lreq);
                    sc.stats.multi_fullnet_launches++;
                }
            };

            if (shared_jit) {
                const double hc_tjit0 = do_hc_prof ? hc_now_ms() : 0.0;
                auto pc = build_hc_moe_pc(0u, i, route, /*upload_routes=*/true);
                auto prep_peer_routes = [&](size_t r) {
                    auto& scr = *ctx.multi_sub_ctxs[r];
                    // Sync peer rank before writing its route tables / reusing packed wave ION from layer i-1.
                    rs[r].rt->sync();
                    if (vec_s4) {
                        MoeFfnPrefillConfig pcr_tmp = pc;
                        upload_moe_routes(scr, route, (*plans)[r].moe_base, (*plans)[r].moe, pcr_tmp);
                    }
                };

                struct SharedWaveMeta {
                    std::array<size_t, kCoreNum> b_sz{}, g_sz{};
                    std::array<int32_t, kCoreNum> b_cnt{}, g_cnt{};
                    std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
                    size_t total_pack = 0;
                    bool packed = false;
                };
                auto compile_once_r0 = [&](int slot, const MoeFfnPrefillConfig& wpc,
                                           MultiFullnetRequest& out_r0, SharedWaveMeta& meta) {
                    auto& cmd_tmp = rank_moe_cmds[0];
                    if (r0_mmap_cmd) {
                        auto& bdc_pool = sc0.moe_prefill_bdc[slot];
                        auto& gdma_pool = sc0.moe_prefill_gdma[slot];
                        std::array<size_t, kCoreNum> bdc_cap{}, gdma_cap{};
                        estimate_moe_ffn_prefill_bytes(wpc, route, bdc_cap, gdma_cap, nc);
                        for (uint32_t c = 0; c < nc; ++c) {
                            sc0.ensure_ion(bdc_pool[c], std::max<size_t>(bdc_cap[c], 65536u));
                            sc0.ensure_ion(gdma_pool[c], std::max<size_t>(gdma_cap[c], 65536u));
                            cmd_tmp.core(c).bind_external_buffers(
                                static_cast<uint8_t*>(bdc_pool[c].map()), bdc_pool[c].size(),
                                static_cast<uint8_t*>(gdma_pool[c].map()), gdma_pool[c].size());
                        }
                        emit_moe_ffn_prefill_4core(
                            cmd_tmp, wpc, route, /*finalize_in_workers=*/true,
                            [&](uint32_t c, size_t b_sz, size_t g_sz) {
                                bdc_pool[c].flush(0, b_sz);
                                gdma_pool[c].flush(0, g_sz);
                            });
                        out_r0 = MultiFullnetRequest{};
                        out_r0.num_cores = nc;
                        out_r0.inputs.push_back({sc0.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        out_r0.inputs.push_back({rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        for (uint32_t c = 0; c < nc; ++c) {
                            meta.b_sz[c] = cmd_tmp.core(c).bdc_size();
                            meta.g_sz[c] = cmd_tmp.core(c).gdma_size();
                            meta.b_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count());
                            meta.g_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count());
                            out_r0.bdc_cmd_addrs[c] = bdc_pool[c].device_addr();
                            out_r0.gdma_cmd_addrs[c] = gdma_pool[c].device_addr();
                            out_r0.cmd_groups[c].push_back(CmdGroupDesc{
                                meta.b_cnt[c], meta.g_cnt[c],
                                static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
                            cmd_tmp.core(c).unbind_external_buffers();
                        }
                        meta.packed = false;
                    } else {
                        for (uint32_t c = 0; c < nc; ++c) cmd_tmp.core(c).unbind_external_buffers();
                        cmd_tmp.reset();
                        emit_moe_ffn_prefill_4core(cmd_tmp, wpc, route, /*finalize_in_workers=*/true);
                        size_t total_pack = 0;
                        for (uint32_t c = 0; c < nc; ++c) {
                            meta.b_sz[c] = cmd_tmp.core(c).bdc_size();
                            meta.g_sz[c] = cmd_tmp.core(c).gdma_size();
                            meta.b_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).bdc_cmd_count());
                            meta.g_cnt[c] = static_cast<int32_t>(cmd_tmp.core(c).gdma_cmd_count());
                            total_pack = align_up_sz(total_pack, 256u);
                            meta.bdc_off[c] = total_pack;
                            total_pack += meta.b_sz[c];
                            total_pack = align_up_sz(total_pack, 256u);
                            meta.gdma_off[c] = total_pack;
                            total_pack += meta.g_sz[c];
                        }
                        total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                        meta.total_pack = total_pack;
                        auto& pbuf = shared_wave_pack_bufs[slot];
                        if (pbuf.size() < total_pack) pbuf.resize(total_pack);
                        uint8_t* dst = pbuf.data();
                        for (uint32_t c = 0; c < nc; ++c) {
                            std::memcpy(dst + meta.bdc_off[c], cmd_tmp.core(c).bdc_data(), meta.b_sz[c]);
                            std::memcpy(dst + meta.gdma_off[c], cmd_tmp.core(c).gdma_data(), meta.g_sz[c]);
                        }
                        meta.packed = true;
                        auto& packed_ion = sc0.moe_prefill_cmd_packed[slot];
                        sc0.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
                        packed_ion.upload(dst, total_pack, 0);
                        const uint64_t cmd_base = packed_ion.device_addr();
                        out_r0 = MultiFullnetRequest{};
                        out_r0.num_cores = nc;
                        out_r0.inputs.push_back({sc0.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                        out_r0.inputs.push_back({rs[0].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                        for (uint32_t c = 0; c < nc; ++c) {
                            out_r0.bdc_cmd_addrs[c] = cmd_base + meta.bdc_off[c];
                            out_r0.gdma_cmd_addrs[c] = cmd_base + meta.gdma_off[c];
                            out_r0.cmd_groups[c].push_back(CmdGroupDesc{
                                meta.b_cnt[c], meta.g_cnt[c],
                                static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
                        }
                    }
                };
                auto pack_wave_once = [&](int slot, SharedWaveMeta& meta, bool parallel_pack) {
                    if (meta.packed) return;
                    auto& bdc_pool0 = sc0.moe_prefill_bdc[slot];
                    auto& gdma_pool0 = sc0.moe_prefill_gdma[slot];
                    size_t total_pack = 0;
                    for (uint32_t c = 0; c < nc; ++c) {
                        total_pack = align_up_sz(total_pack, 256u);
                        meta.bdc_off[c] = total_pack;
                        total_pack += meta.b_sz[c];
                        total_pack = align_up_sz(total_pack, 256u);
                        meta.gdma_off[c] = total_pack;
                        total_pack += meta.g_sz[c];
                    }
                    total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                    meta.total_pack = total_pack;
                    auto& pbuf = shared_wave_pack_bufs[slot];
                    if (pbuf.size() < total_pack) pbuf.resize(total_pack);
                    uint8_t* dst = pbuf.data();
                    if (parallel_pack && nc > 1u && total_pack >= 65536u) {
                        g_thread_pool().run_ncore(nc, [&](uint32_t c) {
                            std::memcpy(dst + meta.bdc_off[c], bdc_pool0[c].map(), meta.b_sz[c]);
                            std::memcpy(dst + meta.gdma_off[c], gdma_pool0[c].map(), meta.g_sz[c]);
                        });
                    } else {
                        for (uint32_t c = 0; c < nc; ++c) {
                            std::memcpy(dst + meta.bdc_off[c], bdc_pool0[c].map(), meta.b_sz[c]);
                            std::memcpy(dst + meta.gdma_off[c], gdma_pool0[c].map(), meta.g_sz[c]);
                        }
                    }
                    meta.packed = true;
                };
                auto upload_and_build_peer = [&](size_t r, int slot, const SharedWaveMeta& meta,
                                                 MultiFullnetRequest& out_r) {
                    auto& scr = *ctx.multi_sub_ctxs[r];
                    auto& packed_ion = scr.moe_prefill_cmd_packed[slot];
                    scr.ensure_ion(packed_ion, std::max<size_t>(meta.total_pack, 256ULL * 1024ULL));
                    packed_ion.upload(shared_wave_pack_bufs[slot].data(), meta.total_pack, 0);
                    const uint64_t cmd_base = packed_ion.device_addr();
                    out_r = MultiFullnetRequest{};
                    out_r.num_cores = nc;
                    out_r.inputs.push_back({scr.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    out_r.inputs.push_back({rs[r].wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    for (uint32_t c = 0; c < nc; ++c) {
                        out_r.bdc_cmd_addrs[c] = cmd_base + meta.bdc_off[c];
                        out_r.gdma_cmd_addrs[c] = cmd_base + meta.gdma_off[c];
                        out_r.cmd_groups[c].push_back(CmdGroupDesc{
                            meta.b_cnt[c], meta.g_cnt[c],
                            static_cast<uint32_t>(meta.b_sz[c]), static_cast<uint32_t>(meta.g_sz[c])});
                    }
                };

                if (do_3wave) {
                    const uint32_t n_bks = static_cast<uint32_t>(route.buckets.size());
                    const uint32_t s1 = std::max<uint32_t>(2u, n_bks / 6u);
                    const uint32_t s2 = std::max<uint32_t>(s1 + 2u, (n_bks * 55u) / 100u);

                    MoeFfnPrefillConfig w0 = pc;
                    w0.bucket_begin = 0u; w0.bucket_end = s1;
                    w0.emit_stage1_gather = true; w0.emit_stage4_scatter = false;
                    MultiFullnetRequest req0_r0;
                    SharedWaveMeta meta0;
                    compile_once_r0(0, w0, req0_r0, meta0);
                    rs[0].rt->launch_async(req0_r0);
                    sc0.stats.multi_fullnet_launches++;
                    pack_wave_once(0, meta0, /*parallel_pack=*/false);

                    MoeFfnPrefillConfig w1 = pc;
                    w1.bucket_begin = s1; w1.bucket_end = s2;
                    w1.emit_stage1_gather = false; w1.emit_shared_expert = false; w1.emit_stage4_scatter = false;
                    MultiFullnetRequest req1_r0;
                    SharedWaveMeta meta1;
                    group.parallel_run([&](size_t r) {
                        if (r == 0u) {
                            compile_once_r0(1, w1, req1_r0, meta1);
                            rs[0].rt->launch_async(req1_r0);
                            sc0.stats.multi_fullnet_launches++;
                            pack_wave_once(1, meta1, /*parallel_pack=*/false);
                        } else {
                            prep_peer_routes(r);
                            MultiFullnetRequest req0_r;
                            upload_and_build_peer(r, 0, meta0, req0_r);
                            rs[r].rt->launch_async(req0_r);
                            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                        }
                    });

                    MoeFfnPrefillConfig w2 = pc;
                    w2.bucket_begin = s2; w2.bucket_end = n_bks;
                    w2.emit_stage1_gather = false; w2.emit_shared_expert = false; w2.emit_stage4_scatter = true;
                    MultiFullnetRequest req2_r0;
                    SharedWaveMeta meta2;
                    group.parallel_run([&](size_t r) {
                        if (r == 0u) {
                            compile_once_r0(2, w2, req2_r0, meta2);
                            rs[0].rt->launch_async(req2_r0);
                            sc0.stats.multi_fullnet_launches++;
                            push_tail_for_rank(0u);
                            pack_wave_once(2, meta2, /*parallel_pack=*/false);
                        } else {
                            MultiFullnetRequest req1_r;
                            upload_and_build_peer(r, 1, meta1, req1_r);
                            rs[r].rt->launch_async(req1_r);
                            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                        }
                    });

                    group.parallel_run([&](size_t r) {
                        if (r == 0u) return;
                        MultiFullnetRequest req2_r;
                        upload_and_build_peer(r, 2, meta2, req2_r);
                        rs[r].rt->launch_async(req2_r);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                        push_tail_for_rank(r);
                    });
                } else if (do_wave_split) {
                    const uint32_t split_idx = static_cast<uint32_t>(
                        std::max<size_t>(2u, route.buckets.size() / wave_div));
                    MoeFfnPrefillConfig w0 = pc;
                    w0.bucket_begin = 0u; w0.bucket_end = split_idx;
                    w0.emit_stage1_gather = true; w0.emit_stage4_scatter = false;
                    MultiFullnetRequest req0_r0;
                    SharedWaveMeta meta0;
                    compile_once_r0(0, w0, req0_r0, meta0);
                    rs[0].rt->launch_async(req0_r0);
                    sc0.stats.multi_fullnet_launches++;
                    pack_wave_once(0, meta0, /*parallel_pack=*/false);

                    MoeFfnPrefillConfig w1 = pc;
                    w1.bucket_begin = split_idx; w1.bucket_end = static_cast<uint32_t>(route.buckets.size());
                    w1.emit_stage1_gather = false; w1.emit_shared_expert = false; w1.emit_stage4_scatter = true;
                    MultiFullnetRequest req1_r0;
                    SharedWaveMeta meta1;
                    group.parallel_run([&](size_t r) {
                        if (r == 0u) {
                            compile_once_r0(1, w1, req1_r0, meta1);
                            rs[0].rt->launch_async(req1_r0);
                            sc0.stats.multi_fullnet_launches++;
                            push_tail_for_rank(0u);
                            pack_wave_once(1, meta1, /*parallel_pack=*/false);
                        } else {
                            prep_peer_routes(r);
                            MultiFullnetRequest req0_r;
                            upload_and_build_peer(r, 0, meta0, req0_r);
                            rs[r].rt->launch_async(req0_r);
                            ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                        }
                    });

                    group.parallel_run([&](size_t r) {
                        if (r == 0u) return;
                        MultiFullnetRequest req1_r;
                        upload_and_build_peer(r, 1, meta1, req1_r);
                        rs[r].rt->launch_async(req1_r);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                        push_tail_for_rank(r);
                    });
                } else {
                    const int slot = static_cast<int>(i & 1u);
                    MultiFullnetRequest req_r0;
                    SharedWaveMeta meta;
                    compile_once_r0(slot, pc, req_r0, meta);
                    rs[0].rt->launch_async(req_r0);
                    sc0.stats.multi_fullnet_launches++;
                    push_tail_for_rank(0u);
                    pack_wave_once(slot, meta, /*parallel_pack=*/true);

                    group.parallel_run([&](size_t r) {
                        if (r == 0u) return;
                        prep_peer_routes(r);
                        MultiFullnetRequest req_r;
                        upload_and_build_peer(r, slot, meta, req_r);
                        rs[r].rt->launch_async(req_r);
                        ctx.multi_sub_ctxs[r]->stats.multi_fullnet_launches++;
                        push_tail_for_rank(r);
                    });
                }
                if (do_hc_prof) hc_jit_ms += hc_now_ms() - hc_tjit0;

                const double hc_ts0 = do_hc_prof ? hc_now_ms() : 0.0;
                if (i + 1u < n_layers) {
                    if (is_sparse_fa(i + 1u)) {
                        finish_sparse_fa_if_needed(i + 1u);
                    } else {
                        rs[0].rt->sync();
                    }
                } else {
                    for (size_t rr = 0u; rr < n_ranks; ++rr) rs[rr].rt->sync();
                }
                if (do_hc_prof) hc_sync_ms += hc_now_ms() - hc_ts0;
            } else {
                const double hc_tj0 = do_hc_prof ? hc_now_ms() : 0.0;
                // Non-shared-JIT C2C path (N != 2 or CV84X6_NO_TP_SHARED_JIT=1)
                for (size_t rr = 1u; rr < n_ranks; ++rr) rs[rr].rt->sync();
                group.parallel_run([&](size_t r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    auto& st = rs[r];
                    auto pc = build_hc_moe_pc(r, i, route, /*upload_routes=*/true);
                    MultiCoreCmdBuffer& mcmd = rank_moe_cmds[r];
                    for (uint32_t c = 0; c < nc; ++c) mcmd.core(c).unbind_external_buffers();
                    mcmd.reset();
                    emit_moe_ffn_prefill_4core(mcmd, pc, route, /*finalize_in_workers=*/true);
                    std::array<size_t, kCoreNum> bdc_off{}, gdma_off{};
                    size_t total_pack = 0;
                    for (uint32_t c = 0; c < nc; ++c) {
                        total_pack = align_up_sz(total_pack, 256u);
                        bdc_off[c] = total_pack;
                        total_pack += mcmd.core(c).bdc_size();
                        total_pack = align_up_sz(total_pack, 256u);
                        gdma_off[c] = total_pack;
                        total_pack += mcmd.core(c).gdma_size();
                    }
                    total_pack = align_up_sz(std::max<size_t>(total_pack, 4096u), 256u);
                    if (sc.host_cmd_pack_buf.size() < total_pack) sc.host_cmd_pack_buf.resize(total_pack);
                    uint8_t* dst = sc.host_cmd_pack_buf.data();
                    for (uint32_t c = 0; c < nc; ++c) {
                        std::memcpy(dst + bdc_off[c], mcmd.core(c).bdc_data(), mcmd.core(c).bdc_size());
                        std::memcpy(dst + gdma_off[c], mcmd.core(c).gdma_data(), mcmd.core(c).gdma_size());
                    }
                    const int slot = static_cast<int>(i & 1u);
                    auto& packed_ion = sc.moe_prefill_cmd_packed[slot];
                    sc.ensure_ion(packed_ion, std::max<size_t>(total_pack, 256ULL * 1024ULL));
                    packed_ion.upload(dst, total_pack, 0);
                    MultiFullnetRequest mreq;
                    mreq.num_cores = nc;
                    mreq.inputs.push_back({sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
                    mreq.inputs.push_back({st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                    const uint64_t cmd_base = packed_ion.device_addr();
                    for (uint32_t c = 0; c < nc; ++c) {
                        mreq.bdc_cmd_addrs[c] = cmd_base + bdc_off[c];
                        mreq.gdma_cmd_addrs[c] = cmd_base + gdma_off[c];
                        mreq.cmd_groups[c].push_back(CmdGroupDesc{
                            static_cast<int32_t>(mcmd.core(c).bdc_cmd_count()),
                            static_cast<int32_t>(mcmd.core(c).gdma_cmd_count()),
                            static_cast<uint32_t>(mcmd.core(c).bdc_size()),
                            static_cast<uint32_t>(mcmd.core(c).gdma_size())});
                    }
                    st.rt->launch_async(mreq);
                    sc.stats.multi_fullnet_launches++;
                    push_tail_for_rank(r);
                    st.rt->sync();
                });
                if (i + 1u < n_layers && is_sparse_fa(i + 1u)) {
                    finish_sparse_fa_if_needed(i + 1u);
                }
                if (do_hc_prof) hc_r1_ms += hc_now_ms() - hc_tj0;
            }
        }
        const double hc_thead0 = do_hc_prof ? hc_now_ms() : 0.0;
        // Final HcHead + Sharded LM Head for g.n_outputs rows
        if (g.n_outputs > 0 && g.hc_head.active && g.has_lm_head) {
            const uint32_t n_out = g.n_outputs;
            group.parallel_run([&](size_t r) {
                auto& sc = *ctx.multi_sub_ctxs[r];
                auto& st = rs[r];
                const auto& rg = rank_g[r];
                const auto& pl = (*plans)[r];
                if (!outids_identity && g.inp_out_ids != nullptr && !ctx.host_outids_buf.empty() && n_out <= M) {
                    const size_t row_bytes = static_cast<size_t>(rg.hc_mult) * rg.hidden_size * sizeof(uint16_t);
                    std::vector<uint8_t> cropped(static_cast<size_t>(n_out) * row_bytes);
                    const size_t base = static_cast<size_t>(pl.q4_base + pl.hc.hc_res);
                    if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
                        auto* bp = static_cast<uint8_t*>(sc.neuron_ion.map()) + base;
                        for (uint32_t o = 0; o < n_out; ++o) {
                            const size_t sr = static_cast<size_t>(
                                std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                            sc.neuron_ion.invalidate(base + sr * row_bytes, row_bytes);
                            std::memcpy(cropped.data() + static_cast<size_t>(o) * row_bytes,
                                        bp + sr * row_bytes, row_bytes);
                        }
                        std::memcpy(bp, cropped.data(), cropped.size());
                        sc.neuron_ion.flush(base, cropped.size());
                    } else {
                        for (uint32_t o = 0; o < n_out; ++o) {
                            const size_t sr = static_cast<size_t>(
                                std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                            sc.neuron_ion.download(cropped.data() + static_cast<size_t>(o) * row_bytes,
                                                   row_bytes, base + sr * row_bytes);
                        }
                        sc.neuron_ion.upload(cropped.data(), cropped.size(), base);
                    }
                }

                MultiCoreCmdBuffer hcmd(st.rt->topology());
                HcMixConfig hmc;
                hmc.M = n_out; hmc.has_inject = false; hmc.skip_grouped_rmsnorm = false;
                hmc.tag_act = kTagActNeuron;
                hmc.offset_res_hc = pl.q4_base + pl.hc.hc_res;
                hmc.offset_xn = pl.q4_base + pl.hc.hc_xn;
                hmc.offset_lo = pl.q4_base + pl.hc.hc_lo;
                hmc.offset_gate = pl.q4_base + pl.hc.hc_gate;
                hmc.offset_mixed = pl.neuron.norm;
                hmc.emit_end_barrier = true;
                hmc.base_msg_id = 0x18;
                bind_hc_mix_weights(rg.hc_head, st.wbuf, hmc);
                emit_hc_mix_4core(hcmd, hmc);

                BufferContext* hb = nullptr;
                RepackedTensorInfo hmeta;
                if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
                    throw std::runtime_error("cv84x6-tp-hc: missing lm_head meta");
                }
                Dq2MatMulConfig lm;
                lm.M = n_out; lm.K = rg.hidden_size; lm.N = rg.vocab_size;
                lm.group_size = hmeta.group_size; lm.weight_bits = hmeta.weight_bits;
                lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
                lm.tag_input = kTagActNeuron; lm.offset_input = pl.neuron.norm;
                lm.tag_output = kTagLogitsOut; lm.offset_output = 0;
                lm.tag_weight = kTagLayerWeights; lm.tag_scale_zp = kTagLayerWeights;
                lm.offset_weight = hmeta.w_offset; lm.offset_scale_zp = hmeta.q_offset;
                lm.emit_barriers = true; lm.start_msg_id = 0x20;
                emit_dq2_matmul_4core(hcmd, lm);

                std::vector<TensorBinding> hin = {
                    {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                    {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                    {sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0},
                };
                emit_ephemeral_tp(sc, st.rt, hcmd, hin, 0);
            });
            publish_tp_sharded_logits(ctx, group, g, n_out, rank_g[0].vocab_size, true);
        }
        if (do_hc_prof) {
            const double hc_head_ms = hc_now_ms() - hc_thead0;
            std::fprintf(stderr,
                         "[cv84x6-tp-hc-prof] M=%u kv=%u sparse=%d csuf=%d sel=%u shared=%u/%zu w3=%u: "
                         "pre=%.2fms stage=%.2fms attn0=%.2fms qsa=%.2fms route=%.2fms jit=%.2fms sync=%.2fms head=%.2fms fallback=%.2fms\n",
                         M, kv_bucket, use_qsa_sparse ? 1 : 0, fa_causal_suffix ? 1 : 0,
                         (*plans)[0].prefill_selection[0],
                         hc_shared_cnt, n_layers, hc_wave3_cnt,
                         hc_pre_ms, hc_stage_ms, hc_attn0_ms, hc_qsa_ms, hc_route_ms,
                         hc_jit_ms, hc_sync_ms, hc_head_ms, hc_r1_ms);
        }

        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Path B2: C2C=0 / Scattered Fallback (2 Host AllReduces/layer)
    // Stage scratch ION, WY constants, inputs, RoPE/mask, and run HcInit on all ranks in parallel
    group.parallel_run([&](size_t r) {
        auto& sc = *ctx.multi_sub_ctxs[r];
        auto& st = rs[r];
        const auto& rg = rank_g[r];
        nl[r] = plan_neuron_layout(
            M, rg.hidden_size, st.graph.max_ffn_exp,
            st.graph.n_heads ? st.graph.n_heads : 8u,
            st.graph.n_kv_heads ? st.graph.n_kv_heads : 1u,
            st.graph.head_dim ? st.graph.head_dim : 256u,
            st.graph.any_attn_gate, st.graph.gdn_nk, st.graph.gdn_nv, st.graph.gdn_hd, false);
        ml[r] = plan_moe_scratch_layout(
            M, rg.hidden_size, st.graph.max_ffn_exp, st.graph.max_top_k, st.graph.max_ffn_shexp, M >= 8u);
        q4l[r] = plan_qwen4_scratch_layout(
            M, rg.hidden_size, rg.hc_mult, rg.hc_low_rank,
            ple_emb_dim, st.graph.ple_hist, st.history.gdn_n_seqs,
            st.graph.idx_n_heads, st.graph.idx_head_dim);
        moe_base[r] = nl[r].total_bytes;
        q4_base[r] = moe_base[r] + ml[r].total_bytes;
        rml[r] = plan_rope_mask_layout(M, st.graph.rotary_dim, std::max<uint32_t>(64u, kv_bucket));

        sc.ensure_ion(sc.neuron_ion, q4_base[r] + q4l[r].total_bytes);
        sc.ensure_ion(sc.rope_mask_ion, static_cast<size_t>(rml[r].total_bytes));
        sc.ensure_ion(sc.router_ion, static_cast<size_t>(M) * st.graph.max_experts * sizeof(float));
        if (rg.has_lm_head && g.n_outputs > 0) {
            sc.ensure_ion(sc.logits_ion, static_cast<size_t>(g.n_outputs) * rg.vocab_size * sizeof(uint16_t));
        }
        if (st.graph.n_gdn_layers > 0 && (M / std::max<uint32_t>(1u, st.history.gdn_n_seqs)) > 8u) {
            detail::stage_gdn_wy_constants(
                sc.cached_gdn_wy_bytes, nl[r].gdn_wy_const,
                [&](const void* src, size_t bytes, uint64_t off) {
                    sc.neuron_ion.upload(src, bytes, static_cast<size_t>(off));
                });
        }
        if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
            auto* np = static_cast<uint8_t*>(sc.neuron_ion.map());
            std::memcpy(np + nl[r].hidden, ctx.host_bf16_in.data(), in_bytes);
            sc.neuron_ion.flush(static_cast<size_t>(nl[r].hidden), in_bytes);
            if (ple_bytes > 0) {
                std::memcpy(np + q4_base[r] + q4l[r].ple_emb, host_ple_bf16.data(), ple_bytes);
                sc.neuron_ion.flush(static_cast<size_t>(q4_base[r] + q4l[r].ple_emb), ple_bytes);
            }
        } else {
            sc.neuron_ion.upload(ctx.host_bf16_in.data(), in_bytes, static_cast<size_t>(nl[r].hidden));
            if (ple_bytes > 0) {
                sc.neuron_ion.upload(host_ple_bf16.data(), ple_bytes, static_cast<size_t>(q4_base[r] + q4l[r].ple_emb));
            }
        }
        if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
            auto* rp = static_cast<uint8_t*>(sc.rope_mask_ion.map());
            std::memcpy(rp + rml[r].cos_off, hcos.data(), cs_bytes);
            std::memcpy(rp + rml[r].sin_off, hsin.data(), cs_bytes);
            std::memcpy(rp + rml[r].mask_off, hmask.data(), mask_bytes);
            const size_t lo = std::min({static_cast<size_t>(rml[r].cos_off),
                                        static_cast<size_t>(rml[r].sin_off),
                                        static_cast<size_t>(rml[r].mask_off)});
            const size_t hi = std::max({static_cast<size_t>(rml[r].cos_off) + cs_bytes,
                                        static_cast<size_t>(rml[r].sin_off) + cs_bytes,
                                        static_cast<size_t>(rml[r].mask_off) + mask_bytes});
            sc.rope_mask_ion.flush(lo, hi - lo);
        } else {
            sc.rope_mask_ion.upload(hcos.data(), cs_bytes, static_cast<size_t>(rml[r].cos_off));
            sc.rope_mask_ion.upload(hsin.data(), cs_bytes, static_cast<size_t>(rml[r].sin_off));
            sc.rope_mask_ion.upload(hmask.data(), mask_bytes, static_cast<size_t>(rml[r].mask_off));
        }

        // HcInit
        MultiCoreCmdBuffer init_cmd(st.rt->topology());
        HcInitConfig ic;
        ic.M = M; ic.hidden_size = rg.hidden_size; ic.hc_mult = rg.hc_mult;
        ic.tag_input = kTagActNeuron; ic.offset_input = nl[r].hidden;
        ic.tag_output = kTagActNeuron; ic.offset_output = q4_base[r] + q4l[r].hc_res;
        ic.emit_end_barrier = true; ic.barrier_msg_id = 0x18;
        emit_hc_init_4core(init_cmd, ic);
        std::vector<TensorBinding> in = {
            {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
        emit_ephemeral_tp(sc, st.rt, init_cmd, in, 0);
    });

    std::vector<float> rscores(static_cast<size_t>(M) * gr0.max_experts);
    std::vector<uint16_t> k_raw_h;

    for (size_t i = 0; i < n_layers; ++i) {
        const auto& l0 = rank_g[0].layers[i];

        // A. Optional PLE + HcMix_attn + Sharded Attention (GDN or FA+QSA+wo) -> partial neuron.hidden
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& rg = rank_g[r];
            const auto& l = rg.layers[i];

            if (l.ple.active) {
                MultiCoreCmdBuffer pcmd(st.rt->topology());
                uint16_t pmsg = 0x18;
                emit_ple_layer_tp(pcmd, rg, i, M, ple_emb_dim, nl[r], q4l[r], q4_base[r],
                                  st.wbuf, *st.aux, st.history, kTagGdnConvState, pmsg);
                std::vector<TensorBinding> pin = {
                    {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                    {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                    {st.aux_base, make_tagged_addr(13u, 0), 0},
                    {st.history.ple_conv_run_base, make_tagged_addr(kTagGdnConvState, 0), 0},
                };
                emit_ephemeral_tp(sc, st.rt, pcmd, pin, 0);
            }

            MultiCoreCmdBuffer acmd(st.rt->topology());
            uint16_t amsg = 0x18;
            auto next_m = [&]() {
                uint16_t c = amsg;
                amsg = static_cast<uint16_t>(0x18u + ((amsg - 0x18u + 1u) & 0x3Fu));
                return c;
            };
            {
                HcMixConfig mc;
                mc.M = M; mc.has_inject = true; mc.skip_grouped_rmsnorm = false;
                mc.tag_act = kTagActNeuron;
                mc.offset_res_hc = q4_base[r] + q4l[r].hc_res;
                mc.offset_xn = q4_base[r] + q4l[r].hc_xn;
                mc.offset_lo = q4_base[r] + q4l[r].hc_lo;
                mc.offset_gate = q4_base[r] + q4l[r].hc_gate;
                mc.offset_mixed = nl[r].norm;
                mc.offset_inject = q4_base[r] + q4l[r].hc_inj;
                mc.emit_end_barrier = true;
                mc.base_msg_id = next_m();
                bind_hc_mix_weights(l.hc_attn, st.wbuf, mc);
                emit_hc_mix_4core(acmd, mc);
                amsg = static_cast<uint16_t>(0x18u + ((amsg - 0x18u + 6u) & 0x3Fu));
            }

            std::vector<TensorBinding> ain = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                {sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0},
                {st.aux_base, make_tagged_addr(13u, 0), 0},
            };
            if (l.is_gdn) {
                emit_qwen4_gdn_attn_4core(acmd, l, M, rg.hidden_size, nl[r], st.wbuf, st.graph.rec_buf,
                                          st.aux->layers[i], st.history.gdn_conv4_layer_offs[i],
                                          st.history.gdn_n_seqs, st.history.gdn_conv4_slot_bytes,
                                          st.history.gdn_rec_slot_bytes, amsg);
                ain.push_back({st.history.gdn_conv4_run_base, make_tagged_addr(kTagGdnConvState, 0), 0});
                ain.push_back({st.history.gdn_rec_run_base, make_tagged_addr(kTagGdnRecState, 0), 0});
            } else {
                const bool split_qsa_b = use_qsa_sparse && l.qsa.active;
                if (l.qsa.active && r == 0u) {
                    if (split_qsa_b) {
                        emit_qsa_prep_tp(acmd, l, M, rg.hidden_size, st.graph.rotary_dim,
                                         nl[r].norm, q4_base[r] + q4l[r].qsa_qidx,
                                         q4_base[r] + q4l[r].qsa_kraw, rml[r], st.wbuf, amsg);
                    } else {
                        const uint64_t raw_off = q4_base[r] + q4l[r].qsa_kraw;
                        if (l.qsa.index_k_proj->type == GGML_TYPE_BF16) {
                            Bf16MatMulConfig mk;
                            mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                            mk.tag_input = kTagActNeuron; mk.offset_input = nl[r].norm;
                            mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                            mk.tag_weight = kTagLayerWeights;
                            mk.offset_weight = st.wbuf->offset_of(l.qsa.index_k_proj);
                            mk.emit_barriers = false;
                            emit_bf16_matmul_4core(acmd, mk);
                        } else {
                            BufferContext* tb = nullptr;
                            RepackedTensorInfo mk_m;
                            if (!resolve_weight_meta(l.qsa.index_k_proj, tb, mk_m)) {
                                throw std::runtime_error("cv84x6-tp-hc: missing indexer k_proj meta");
                            }
                            Dq2MatMulConfig mk;
                            mk.M = M; mk.K = rg.hidden_size; mk.N = l.qsa.idx_head_dim;
                            mk.group_size = mk_m.group_size; mk.weight_bits = mk_m.weight_bits;
                            mk.sym_zp_bf16 = mk_m.sym_zp_bf16;
                            mk.tag_input = kTagActNeuron; mk.offset_input = nl[r].norm;
                            mk.tag_output = kTagActNeuron; mk.offset_output = raw_off;
                            mk.tag_weight = kTagLayerWeights; mk.tag_scale_zp = kTagLayerWeights;
                            mk.offset_weight = mk_m.w_offset; mk.offset_scale_zp = mk_m.q_offset;
                            mk.emit_barriers = false;
                            emit_dq2_matmul_4core(acmd, mk);
                        }
                    }
                }
                emit_qwen4_fa_qkv_proj_4core(acmd, l, M, rg.hidden_size, nl[r], amsg);
                GqaAttentionConfig ac;
                ac.M = M; ac.kv_bucket = split_qsa_b ? 64u : kv_bucket; ac.max_seq = st.graph.max_seq;
                ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
                ac.rotary_dim = st.graph.rotary_dim;
                ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                ac.attn_scale = l.attn_scale;
                ac.has_qk_norm = (l.q_norm_w != nullptr);
                ac.attn_output_gate = l.attn_output_gate;
                ac.rms_eps = l.qk_norm_eps;
                ac.kv_write_only = split_qsa_b;
                ac.tag_q = kTagActNeuron; ac.offset_q = nl[r].q;
                ac.tag_k = kTagActNeuron; ac.offset_k = nl[r].k;
                ac.tag_v = kTagActNeuron; ac.offset_v = nl[r].v;
                ac.tag_out = kTagActNeuron; ac.offset_out = nl[r].attn_out;
                ac.tag_qk_norm_w = kTagLayerWeights;
                if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                ac.tag_kv_k_write = kTagKvKWrite; ac.offset_kv_k_write = st.graph.kv_buf->offset_of(l.k_cache);
                ac.tag_kv_v_write = kTagKvVWrite; ac.offset_kv_v_write = st.graph.kv_buf->offset_of(l.v_cache);
                ac.tag_rope_mask = kTagRopeMask;
                ac.offset_rope_cos = rml[r].cos_off;
                ac.offset_rope_sin = rml[r].sin_off;
                ac.offset_attn_mask = rml[r].mask_off;
                if (equal_ms) {
                    ac.n_streams = st.history.gdn_n_seqs;
                    ac.per_stream_kv_read = true;
                    ac.per_token_kv_write = true;
                    for (uint32_t s = 0; s < st.history.gdn_n_seqs; ++s) {
                        ac.kv_read_tags[s] = kMoeMultiKvReadTags[s];
                        ac.kv_write_tags[s] = kMoeMultiKvWriteTags[s];
                        const uint64_t c0 = static_cast<uint64_t>(sc0.host_kidxs_buf[s * ms_tps]);
                        const uint64_t s_off = (c0 / st.graph.max_seq) * st.graph.kv_stream_bytes;
                        const uint64_t loc = c0 % st.graph.max_seq;
                        ain.push_back({st.graph.kv_buf->base_addr + s_off,
                                       make_tagged_addr(kMoeMultiKvReadTags[s], 0), 0});
                        ain.push_back({st.graph.kv_buf->base_addr + s_off + loc * st.graph.head_dim * 2ULL,
                                       make_tagged_addr(kMoeMultiKvWriteTags[s], 0), 0});
                    }
                } else {
                    if (!linear_write) ac.kv_write_runs = fa_runs;
                    const uint64_t kv_s_off = static_cast<uint64_t>(strm0) * st.graph.kv_stream_bytes;
                    ain.push_back({st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvKRead, 0), 0});
                    ain.push_back({st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvVRead, 0), 0});
                    ain.push_back({st.graph.kv_buf->base_addr + kv_s_off + kv_w_shift_p, make_tagged_addr(kTagKvKWrite, 0), 0});
                    ain.push_back({st.graph.kv_buf->base_addr + kv_s_off + kv_w_shift_p, make_tagged_addr(kTagKvVWrite, 0), 0});
                }
                ac.offset_splitk_scratch = nl[r].fa_splitk;
                const bool use_splitk = !split_qsa_b && ac.can_shard_splitk(acmd.num_cores());
                if (!split_qsa_b &&
                    (ac.can_shard_queries(acmd.num_cores()) || ac.can_shard_streams(acmd.num_cores()) || use_splitk)) {
                    ac.kv_ready_msg_id = next_m();
                }
                if (use_splitk) {
                    ac.splitk_ready_msg_id = next_m();
                }
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = next_m();
                emit_gqa_attention_4core(acmd, ac);
                if (!split_qsa_b) {
                    emit_fa_wo_proj(acmd, l, M, rg.hidden_size, nl[r], amsg);
                }
            }
            emit_ephemeral_tp(sc, st.rt, acmd, ain, 0);
        });

        // Update QSA mirror from Rank 0 if FA+QSA (and run sparse QSA scoring + masked FA + Wo if sparse!)
        if (!l0.is_gdn && l0.qsa.active) {
            k_raw_h.resize(static_cast<size_t>(M) * gr0.idx_head_dim);
            const size_t kb = k_raw_h.size() * sizeof(uint16_t);
            const size_t roff = static_cast<size_t>(q4_base[0] + q4l[0].qsa_kraw);
            if (sc0.opt_mmap_ion && sc0.neuron_ion.is_mapped()) {
                sc0.neuron_ion.invalidate(roff, kb);
                std::memcpy(k_raw_h.data(), static_cast<const uint8_t*>(sc0.neuron_ion.map()) + roff, kb);
            } else {
                sc0.neuron_ion.download(k_raw_h.data(), kb, roff);
            }
            sc0.qsa_idx_mirrors[l0.qsa.idx_cache].last_pool_cells.clear();
            update_qsa_idx_cache_layer(sc0, l0, M, gr0.max_seq, gr0.n_kv_streams,
                                       k_raw_h.data(), gr0.host_idx_k_idxs.data(),
                                       gr0.host_new_pool_idxs.data(), gr0.host_new_pool_rep.data(),
                                       gr0.host_new_pool_pos.data(), gr0.n_new_pools, sc0.qsa_rope_table);

            if (use_qsa_sparse) {
                run_qsa_score_and_mask_rank0(sc0, rs[0].rt, gr0, l0, M, qsa_n_kv, kv_bucket,
                                             qsa_score_width, q4_base[0] + q4l[0].qsa_qidx, hmask.data());
                group.parallel_run([&](size_t r) {
                    auto& sc = *ctx.multi_sub_ctxs[r];
                    auto& st = rs[r];
                    const auto& rg = rank_g[r];
                    const auto& l = rg.layers[i];
                    if (sc.opt_mmap_ion && sc.rope_mask_ion.is_mapped()) {
                        std::memcpy(static_cast<uint8_t*>(sc.rope_mask_ion.map()) + rml[r].mask_off,
                                    hmask.data(), mask_bytes);
                        sc.rope_mask_ion.flush(static_cast<size_t>(rml[r].mask_off), mask_bytes);
                    } else {
                        sc.rope_mask_ion.upload(hmask.data(), mask_bytes, static_cast<size_t>(rml[r].mask_off));
                    }
                    MultiCoreCmdBuffer fcmd(st.rt->topology());
                    uint16_t fmsg = 0x18;
                    auto next_fm = [&]() {
                        uint16_t c = fmsg;
                        fmsg = static_cast<uint16_t>(0x18u + ((fmsg - 0x18u + 1u) & 0x3Fu));
                        return c;
                    };
                    GqaAttentionConfig ac;
                    ac.M = M; ac.kv_bucket = kv_bucket; ac.max_seq = st.graph.max_seq;
                    ac.n_heads = l.n_heads; ac.n_kv_heads = l.n_kv_heads; ac.head_dim = l.head_dim;
                    ac.rotary_dim = st.graph.rotary_dim;
                    ac.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
                    ac.attn_scale = l.attn_scale;
                    ac.has_qk_norm = (l.q_norm_w != nullptr);
                    ac.attn_output_gate = l.attn_output_gate;
                    ac.rms_eps = l.qk_norm_eps;
                    ac.skip_kv_write = true;
                    ac.tag_q = kTagActNeuron; ac.offset_q = nl[r].q;
                    ac.tag_k = kTagActNeuron; ac.offset_k = nl[r].k;
                    ac.tag_v = kTagActNeuron; ac.offset_v = nl[r].v;
                    ac.tag_out = kTagActNeuron; ac.offset_out = nl[r].attn_out;
                    ac.tag_qk_norm_w = kTagLayerWeights;
                    if (l.q_norm_w) ac.offset_q_norm_w = st.wbuf->offset_of(l.q_norm_w);
                    if (l.k_norm_w) ac.offset_k_norm_w = st.wbuf->offset_of(l.k_norm_w);
                    ac.tag_kv_k_read = kTagKvKRead; ac.offset_kv_k_read = st.graph.kv_buf->offset_of(l.k_cache);
                    ac.tag_kv_v_read = kTagKvVRead; ac.offset_kv_v_read = st.graph.kv_buf->offset_of(l.v_cache);
                    ac.tag_rope_mask = kTagRopeMask;
                    ac.offset_rope_cos = rml[r].cos_off;
                    ac.offset_rope_sin = rml[r].sin_off;
                    ac.offset_attn_mask = rml[r].mask_off;
                    ac.offset_splitk_scratch = nl[r].fa_splitk;
                    const bool use_splitk = ac.can_shard_splitk(fcmd.num_cores());
                    if (use_splitk) ac.splitk_ready_msg_id = next_fm();
                    ac.emit_end_barrier = true;
                    ac.barrier_msg_id = next_fm();
                    emit_gqa_attention_4core(fcmd, ac);
                    emit_fa_wo_proj(fcmd, l, M, rg.hidden_size, nl[r], fmsg);
                    const uint64_t kv_s_off = static_cast<uint64_t>(strm0) * st.graph.kv_stream_bytes;
                    std::vector<TensorBinding> fin = {
                        {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                        {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                        {sc.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0},
                        {st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvKRead, 0), 0},
                        {st.graph.kv_buf->base_addr + kv_s_off, make_tagged_addr(kTagKvVRead, 0), 0},
                    };
                    emit_ephemeral_tp(sc, st.rt, fcmd, fin, 0);
                });
            }
        }

        // B. AllReduce Attention output across ranks
        if (!ffn_only) {
            allreduce_hidden_tp(ctx, group, nl[0].hidden, static_cast<size_t>(M) * g.hidden_size);
        }

        // C. HcCombine_attn + HcMix_ffn + Router on all ranks in parallel
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            MultiCoreCmdBuffer rcmd(st.rt->topology());
            uint16_t rmsg = 0x18;
            emit_qwen4_post_attn_to_router_4core(rcmd, rank_g[r], i, M, nl[r], q4l[r], q4_base[r],
                                                 st.wbuf, *st.aux, /*emit_wo=*/false, rmsg, nullptr);
            std::vector<TensorBinding> rin = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                {st.aux_base, make_tagged_addr(13u, 0), 0},
                {sc.router_ion.device_addr(), make_tagged_addr(11u, 0), 0},
            };
            emit_ephemeral_tp(sc, st.rt, rcmd, rin, 0);
        });

        // D. Route once on Host from Rank 0 router_ion (guaranteed 100% identical buckets across ranks!)
        const float* scores_ptr = nullptr;
        const size_t rb = static_cast<size_t>(M) * l0.moe.n_experts * sizeof(float);
        if (sc0.opt_mmap_ion && sc0.router_ion.is_mapped()) {
            sc0.router_ion.invalidate(0, rb);
            scores_ptr = static_cast<const float*>(sc0.router_ion.map());
        } else {
            sc0.router_ion.download(rscores.data(), rb, 0);
            scores_ptr = rscores.data();
        }
        MoeRoutingParams rp;
        rp.n_experts = l0.moe.n_experts;
        rp.top_k = l0.moe.top_k;
        rp.gating_func = l0.moe.gating_func;
        rp.normalize_weights = l0.moe.normalize_weights;
        rp.norm_eps = l0.moe.norm_eps;
        rp.clamp_min = l0.moe.clamp_min;
        rp.weights_scale = l0.moe.weights_scale;
        const bool probs_on_npu = (rp.gating_func == MoeGatingFunc::Softmax ||
                                   rp.gating_func == MoeGatingFunc::Sigmoid);
        const float* bias_p = rs[0].aux->layers[i].exp_probs_b_host.empty()
                                  ? nullptr
                                  : rs[0].aux->layers[i].exp_probs_b_host.data();
        const MoeRouteResult route = moe_route_tokens(scores_ptr, M, rp, probs_on_npu, bias_p, 2048u);

        // E. Sharded MoE FFN on all ranks in parallel -> partial neuron.hidden
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& rg = rank_g[r];
            const auto& l = rg.layers[i];
            const auto& mw = st.graph.moe_w[i];

            MoeFfnPrefillConfig pc;
            pc.M = M;
            pc.hidden_size = rg.hidden_size;
            pc.ffn_exp_size = l.moe.ffn_exp_size;
            pc.group_size = mw.group_size;
            pc.gate_bits = mw.gate_bits; pc.gate_sym_zp = mw.gate_sym_zp;
            pc.up_bits = mw.up_bits; pc.up_sym_zp = mw.up_sym_zp;
            pc.down_bits = mw.down_bits; pc.down_sym_zp = mw.down_sym_zp;
            pc.tag_weights = kTagLayerWeights;
            pc.base_gate_w = mw.gate_w; pc.base_gate_q = mw.gate_q; pc.stride_gate = mw.stride_gate;
            pc.base_up_w = mw.up_w; pc.base_up_q = mw.up_q; pc.stride_up = mw.stride_up;
            pc.base_down_w = mw.down_w; pc.base_down_q = mw.down_q; pc.stride_down = mw.stride_down;
            pc.gate_sliced = mw.gate_sliced;
            pc.up_sliced = mw.up_sliced;
            pc.down_sliced = mw.down_sliced;
            pc.has_shared_expert = mw.has_shared;
            pc.has_shared_gate = mw.has_shared_gate;
            pc.ffn_shexp_size = l.moe.ffn_shexp_size;
            pc.shexp_gate_bits = mw.sh_gate_bits; pc.shexp_gate_sym_zp = mw.sh_gate_sym_zp;
            pc.shexp_up_bits = mw.sh_up_bits; pc.shexp_up_sym_zp = mw.sh_up_sym_zp;
            pc.shexp_down_bits = mw.sh_down_bits; pc.shexp_down_sym_zp = mw.sh_down_sym_zp;
            pc.offset_shexp_gate_w = mw.sh_gate_w; pc.offset_shexp_gate_q = mw.sh_gate_q;
            pc.offset_shexp_up_w = mw.sh_up_w; pc.offset_shexp_up_q = mw.sh_up_q;
            pc.offset_shexp_down_w = mw.sh_down_w; pc.offset_shexp_down_q = mw.sh_down_q;
            pc.offset_shexp_gate_inp = mw.sh_gate_inp;
            pc.shared_gate_bf16 = mw.sh_gate_bf16;
            pc.tag_act = kTagActNeuron;
            pc.offset_norm_x = nl[r].norm;
            pc.offset_hidden = nl[r].hidden;
            pc.offset_packed_in = moe_base[r] + ml[r].packed_in;
            pc.offset_packed_swiglu = moe_base[r] + ml[r].packed_swiglu;
            pc.offset_packed_out = moe_base[r] + ml[r].packed_out;
            pc.offset_shexp_swiglu = moe_base[r] + ml[r].shexp_swiglu;
            pc.offset_shexp_out = moe_base[r] + ml[r].shexp_out;
            pc.offset_shexp_gate_f = moe_base[r] + ml[r].shexp_gate_f;
            if (vec_s4) upload_moe_routes(sc, route, moe_base[r], ml[r], pc);
            pc.emit_shared_expert = mw.has_shared;
            pc.vectorize_scatter_64lane = vec_s4;
            pc.cross_bucket_zero_bubble = cb_zb;
            pc.fuse_residual_add = false;
            pc.emit_start_barrier = false;
            pc.emit_end_barrier = true;
            pc.base_msg_id = 0x18;

            MultiCoreCmdBuffer mcmd(st.rt->topology());
            emit_moe_ffn_prefill_4core(mcmd, pc, route, /*finalize_in_workers=*/true);
            std::vector<TensorBinding> min = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
            };
            emit_ephemeral_tp(sc, st.rt, mcmd, min, 1);
        });

        // F. AllReduce MoE FFN output across ranks
        allreduce_hidden_tp(ctx, group, nl[0].hidden, static_cast<size_t>(M) * g.hidden_size);

        // G. HcCombine_ffn on all ranks in parallel
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            MultiCoreCmdBuffer ccmd(st.rt->topology());
            HcCombineConfig cc;
            cc.M = M;
            cc.hidden_size = rank_g[r].hidden_size;
            cc.hc_mult = rank_g[r].hc_mult;
            cc.tag_act = kTagActNeuron;
            cc.offset_res_hc = q4_base[r] + q4l[r].hc_res;
            cc.offset_block_out = nl[r].hidden;
            cc.offset_inject = q4_base[r] + q4l[r].hc_inj;
            cc.offset_res_out = q4_base[r] + q4l[r].hc_res;
            cc.fuse_next_rmsnorm = false;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = 0x18;
            emit_hc_combine_4core(ccmd, cc);
            std::vector<TensorBinding> cin = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0}};
            emit_ephemeral_tp(sc, st.rt, ccmd, cin, 0);
        });
    }

    // Final HcHead + Sharded LM Head for g.n_outputs rows
    if (g.n_outputs > 0 && g.hc_head.active && g.has_lm_head) {
        const uint32_t n_out = g.n_outputs;
        group.parallel_run([&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            auto& st = rs[r];
            const auto& rg = rank_g[r];
            if (!outids_identity && g.inp_out_ids != nullptr && !ctx.host_outids_buf.empty() && n_out <= M) {
                const size_t row_bytes = static_cast<size_t>(rg.hc_mult) * rg.hidden_size * sizeof(uint16_t);
                std::vector<uint8_t> cropped(static_cast<size_t>(n_out) * row_bytes);
                const size_t base = static_cast<size_t>(q4_base[r] + q4l[r].hc_res);
                if (sc.opt_mmap_ion && sc.neuron_ion.is_mapped()) {
                    auto* bp = static_cast<uint8_t*>(sc.neuron_ion.map()) + base;
                    for (uint32_t o = 0; o < n_out; ++o) {
                        const size_t sr = static_cast<size_t>(
                            std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                        sc.neuron_ion.invalidate(base + sr * row_bytes, row_bytes);
                        std::memcpy(cropped.data() + static_cast<size_t>(o) * row_bytes,
                                    bp + sr * row_bytes, row_bytes);
                    }
                    std::memcpy(bp, cropped.data(), cropped.size());
                    sc.neuron_ion.flush(base, cropped.size());
                } else {
                    for (uint32_t o = 0; o < n_out; ++o) {
                        const size_t sr = static_cast<size_t>(
                            std::clamp<int32_t>(ctx.host_outids_buf[o], 0, static_cast<int32_t>(M) - 1));
                        sc.neuron_ion.download(cropped.data() + static_cast<size_t>(o) * row_bytes,
                                               row_bytes, base + sr * row_bytes);
                    }
                    sc.neuron_ion.upload(cropped.data(), cropped.size(), base);
                }
            }

            MultiCoreCmdBuffer hcmd(st.rt->topology());
            HcMixConfig hmc;
            hmc.M = n_out;
            hmc.has_inject = false;
            hmc.skip_grouped_rmsnorm = false;
            hmc.tag_act = kTagActNeuron;
            hmc.offset_res_hc = q4_base[r] + q4l[r].hc_res;
            hmc.offset_xn = q4_base[r] + q4l[r].hc_xn;
            hmc.offset_lo = q4_base[r] + q4l[r].hc_lo;
            hmc.offset_gate = q4_base[r] + q4l[r].hc_gate;
            hmc.offset_mixed = nl[r].norm;
            hmc.emit_end_barrier = true;
            hmc.base_msg_id = 0x18;
            bind_hc_mix_weights(rg.hc_head, st.wbuf, hmc);
            emit_hc_mix_4core(hcmd, hmc);

            BufferContext* hb = nullptr;
            RepackedTensorInfo hmeta;
            if (!resolve_weight_meta(rg.lm_head_w, hb, hmeta)) {
                throw std::runtime_error("cv84x6-tp-hc: missing lm_head meta");
            }
            Dq2MatMulConfig lm;
            lm.M = n_out;
            lm.K = rg.hidden_size;
            lm.N = rg.vocab_size;
            lm.group_size = hmeta.group_size;
            lm.weight_bits = hmeta.weight_bits;
            lm.sym_zp_bf16 = hmeta.sym_zp_bf16;
            lm.tag_input = kTagActNeuron;
            lm.offset_input = nl[r].norm;
            lm.tag_output = kTagLogitsOut;
            lm.offset_output = 0;
            lm.tag_weight = kTagLayerWeights;
            lm.tag_scale_zp = kTagLayerWeights;
            lm.offset_weight = hmeta.w_offset;
            lm.offset_scale_zp = hmeta.q_offset;
            lm.emit_barriers = true;
            lm.start_msg_id = 0x20;
            emit_dq2_matmul_4core(hcmd, lm);

            std::vector<TensorBinding> hin = {
                {sc.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
                {st.wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
                {sc.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0},
            };
            emit_ephemeral_tp(sc, st.rt, hcmd, hin, 0);
        });
        publish_tp_sharded_logits(ctx, group, g, n_out, rank_g[0].vocab_size, true);
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
