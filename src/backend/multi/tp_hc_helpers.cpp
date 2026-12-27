// SPDX-License-Identifier: Apache-2.0
#include "tp_hc_internal.hpp"
#include "backend/conversion.hpp"
#include "backend/workers.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "qsa_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace cv84x6::backend {

#ifdef CV84X6_ENABLE_BMLIB

void PleIonCache::reset() {
    shards.clear();
    table_data = nullptr;
    table_bytes = 0;
    total_rows = 0;
    row_stride = 0;
    ready = false;
    attempted = false;
}

bool PleIonCache::ensure_loaded(BackendContext& ctx, const ggml_tensor* table) {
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

void PleIonCache::gather_rows(GgmlType type, const int32_t* ids, uint32_t count,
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

TpHcCache& ensure_tp_hc_cache(BackendContext& ctx) {
    if (!ctx.tp_hc_cache) {
        ctx.tp_hc_cache = std::make_shared<TpHcCache>();
    }
    return *static_cast<TpHcCache*>(ctx.tp_hc_cache.get());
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
                       uint16_t barrier_msg_id) {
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
                                  float* dst_mask, bool already_joined) {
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

PreparedLaunch make_tp_hc_prepared_launch(const MultiFullnetRequest& req) {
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

#endif

} // namespace cv84x6::backend
