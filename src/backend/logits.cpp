#include "logits.hpp"
#include "buffer.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "multi/sharding.hpp"
#include "vision_request.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

bool try_materialize_pending_logits(BufferContext* bctx, uint64_t base_off, void* dst, size_t offset, size_t size) {
    PendingLogitsEntry entry;
    {
        std::lock_guard<std::mutex> lk(bctx->mu);
        auto it = bctx->pending_logits.find(base_off);
        if (it == bctx->pending_logits.end()) return false;
        entry = it->second;
    }
    if (!entry.backend_ctx || entry.gen != entry.backend_ctx->pending_logits_gen) {
        std::lock_guard<std::mutex> lk(bctx->mu);
        bctx->pending_logits.erase(base_off);
        return false;
    }

    auto& ctx = *entry.backend_ctx;
    if (ctx.dev_ctx && ctx.dev_ctx->rt) {
        ctx.dev_ctx->rt->sync_if_inflight();
    }
    const size_t total_elems = static_cast<size_t>(entry.n_outputs) * entry.vocab_size;
    const size_t total_f32_bytes = total_elems * sizeof(float);
    if (offset > total_f32_bytes || size > total_f32_bytes - offset) return false;
    if (size == 0) return true;
    const bool aligned = (offset % sizeof(float)) == 0 && (size % sizeof(float)) == 0 &&
                         (reinterpret_cast<uintptr_t>(dst) % alignof(float)) == 0;

    if (entry.kind == PendingLogitsKind::ReadyNormIon) {
        // Tensor reads are byte ranges, even for a deferred BF16 result.
        const size_t elem_off = offset / sizeof(float);
        const size_t prefix = offset % sizeof(float);
        const size_t elem_cnt = (prefix + size + sizeof(float) - 1) / sizeof(float);
        if (!aligned) ctx.host_f32_out.resize(elem_cnt);
        auto* out = aligned ? static_cast<float*>(dst) : ctx.host_f32_out.data();
        const auto* mapped = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        const size_t bf_off = static_cast<size_t>(entry.norm_ion_off) + elem_off * sizeof(uint16_t);
        if (mapped) {
            ctx.neuron_ion.invalidate(bf_off, elem_cnt * sizeof(uint16_t));
            bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(mapped + bf_off), out, elem_cnt);
        } else {
            ctx.host_bf16_out.resize(elem_cnt);
            ctx.neuron_ion.download(ctx.host_bf16_out.data(), elem_cnt * sizeof(uint16_t), bf_off);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), out, elem_cnt);
        }
        if (!aligned) std::memcpy(dst, reinterpret_cast<const uint8_t*>(out) + prefix, size);
        return true;
    }

    if (entry.kind == PendingLogitsKind::ReadyMultiIon) {
        const size_t n_ranks = ctx.multi_sub_ctxs.size();
        if (n_ranks == 0) return false;
        const bool replicated_head = (entry.multi_vocab_rank == entry.vocab_size);
        const bool align16_ok = is_aligned_shardable(entry.vocab_size, static_cast<uint32_t>(n_ranks), 16u);
        if (!replicated_head && !align16_ok && (entry.vocab_size % static_cast<uint32_t>(n_ranks)) != 0) {
            return false;
        }
        const uint32_t split_align = align16_ok ? 16u : 1u;
        const bool full_aligned = aligned && offset == 0 && size == total_f32_bytes;
        if (!full_aligned) {
            ctx.host_f32_out.resize(total_elems);
        }
        float* out_base = full_aligned ? static_cast<float*>(dst) : ctx.host_f32_out.data();
        auto read_rank = [&](size_t r) {
            auto& sc = *ctx.multi_sub_ctxs[r];
            if (sc.dev_ctx && sc.dev_ctx->rt) sc.dev_ctx->rt->sync_if_inflight();
            const uint32_t v_rank = replicated_head
                                        ? entry.vocab_size
                                        : aligned_shard_len(entry.vocab_size, static_cast<uint32_t>(n_ranks),
                                                            static_cast<uint32_t>(r), split_align);
            const uint32_t v_off = replicated_head
                                       ? 0u
                                       : aligned_shard_offset(entry.vocab_size, static_cast<uint32_t>(n_ranks),
                                                              static_cast<uint32_t>(r), split_align);
            if (v_rank == 0u) return;
            const size_t rank_elems = static_cast<size_t>(entry.n_outputs) * v_rank;
            const uint16_t* mapped = sc.opt_mmap_ion
                                         ? static_cast<const uint16_t*>(sc.logits_ion.map())
                                         : nullptr;
            const uint16_t* src_bf = nullptr;
            if (mapped) {
                sc.logits_ion.invalidate(0, rank_elems * sizeof(uint16_t));
                src_bf = mapped;
            } else {
                sc.host_bf16_out.resize(rank_elems);
                sc.logits_ion.download(sc.host_bf16_out.data(), rank_elems * sizeof(uint16_t), 0);
                src_bf = sc.host_bf16_out.data();
            }
            for (uint32_t row = 0; row < entry.n_outputs; ++row) {
                bf16_to_f32_vec(src_bf + static_cast<size_t>(row) * v_rank,
                                out_base + static_cast<size_t>(row) * entry.vocab_size + v_off,
                                v_rank);
            }
        };
        if (replicated_head) {
            read_rank(0u);
        } else if (ctx.dev_ctx && ctx.dev_ctx->multi_group) {
            ctx.dev_ctx->multi_group->parallel_run(read_rank);
        } else {
            for (size_t r = 0; r < n_ranks; ++r) read_rank(r);
        }
        if (!full_aligned) {
            std::memcpy(dst, reinterpret_cast<const uint8_t*>(out_base) + offset, size);
        }
        return true;
    }

    if (entry.kind == PendingLogitsKind::ReadyIon) {
        auto tp0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Direct zero-copy read of BF16 logits -> 4-thread 8x NEON BF16-to-FP32 straight into caller's dst!
        const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                            ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                            : nullptr;
        const size_t row_stride = (entry.vocab_stride > entry.vocab_size) ? entry.vocab_stride : entry.vocab_size;
        if (aligned) {
            const size_t elem_off = offset / 4u;
            const size_t elem_cnt = size / 4u;
            if (row_stride == entry.vocab_size) {
                if (mapped_logits) {
                    ctx.logits_ion.invalidate(elem_off * sizeof(uint16_t), elem_cnt * sizeof(uint16_t));
                    bf16_to_f32_vec(mapped_logits + elem_off, static_cast<float*>(dst), elem_cnt);
                } else {
                    ctx.host_bf16_out.resize(elem_cnt);
                    ctx.logits_ion.download(ctx.host_bf16_out.data(), elem_cnt * sizeof(uint16_t),
                                            elem_off * sizeof(uint16_t));
                    bf16_to_f32_vec(ctx.host_bf16_out.data(), static_cast<float*>(dst), elem_cnt);
                }
            } else {
                // Strided padded rows (e.g. non-multiple-of-16 vocab padded for 4-core NPU LM head)
                size_t cur_e = elem_off;
                size_t rem = elem_cnt;
                float* out_f = static_cast<float*>(dst);
                while (rem > 0) {
                    const size_t r = cur_e / entry.vocab_size;
                    const size_t c = cur_e % entry.vocab_size;
                    const size_t chunk = std::min(rem, static_cast<size_t>(entry.vocab_size) - c);
                    const size_t bf_idx = r * row_stride + c;
                    if (mapped_logits) {
                        ctx.logits_ion.invalidate(bf_idx * sizeof(uint16_t), chunk * sizeof(uint16_t));
                        bf16_to_f32_vec(mapped_logits + bf_idx, out_f, chunk);
                    } else {
                        ctx.host_bf16_out.resize(chunk);
                        ctx.logits_ion.download(ctx.host_bf16_out.data(), chunk * sizeof(uint16_t),
                                                bf_idx * sizeof(uint16_t));
                        bf16_to_f32_vec(ctx.host_bf16_out.data(), out_f, chunk);
                    }
                    cur_e += chunk;
                    out_f += chunk;
                    rem -= chunk;
                }
            }
            if (ctx.profile) {
                ctx.prof.dec_get_us += us_since(tp0);
                ctx.prof.dec_get_calls++;
            }
            return true;
        }
        ctx.host_f32_out.resize(total_elems);
        if (row_stride == entry.vocab_size) {
            if (mapped_logits) {
                ctx.logits_ion.invalidate(0, total_elems * sizeof(uint16_t));
                bf16_to_f32_vec(mapped_logits, ctx.host_f32_out.data(), total_elems);
            } else {
                ctx.host_bf16_out.resize(total_elems);
                ctx.logits_ion.download(ctx.host_bf16_out.data(), total_elems * sizeof(uint16_t), 0);
                bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), total_elems);
            }
        } else {
            for (size_t r = 0; r < entry.n_outputs; ++r) {
                const size_t bf_idx = r * row_stride;
                float* out_f = ctx.host_f32_out.data() + r * entry.vocab_size;
                if (mapped_logits) {
                    ctx.logits_ion.invalidate(bf_idx * sizeof(uint16_t), entry.vocab_size * sizeof(uint16_t));
                    bf16_to_f32_vec(mapped_logits + bf_idx, out_f, entry.vocab_size);
                } else {
                    ctx.host_bf16_out.resize(entry.vocab_size);
                    ctx.logits_ion.download(ctx.host_bf16_out.data(), entry.vocab_size * sizeof(uint16_t),
                                            bf_idx * sizeof(uint16_t));
                    bf16_to_f32_vec(ctx.host_bf16_out.data(), out_f, entry.vocab_size);
                }
            }
        }
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(ctx.host_f32_out.data()) + offset, size);
        if (ctx.profile) {
            ctx.prof.dec_get_us += us_since(tp0);
            ctx.prof.dec_get_calls++;
        }
        return true;
    }

    auto tp_head0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const bool full_direct = aligned && offset == 0 && size == total_f32_bytes;
    const uint32_t head_chunk_max = 256u;
    if (!materialize_deferred_head_direct(entry, dst, offset, size)) return false;

    if (ctx.profile) {
        ctx.prof.pp_head_us += us_since(tp_head0);
    }

    if (!full_direct) {
        // Promote once for subsequent slices, including device copies.
        bctx->write_raw(base_off, ctx.host_f32_out.data(), total_f32_bytes);
        bctx->record_write(base_off, ctx.host_f32_out.data(), total_f32_bytes, true);
    } else if (entry.n_outputs <= head_chunk_max) {
        // Single-chunk logits remain live in logits_ion for any follow-up read
        std::lock_guard<std::mutex> lk(bctx->mu);
        auto it = bctx->pending_logits.find(base_off);
        if (it != bctx->pending_logits.end() && it->second.gen == entry.gen) {
            it->second.kind = PendingLogitsKind::ReadyIon;
        }
    } else {
        // Only the last chunk remains in logits_ion. Preserve the full
        // logical tensor before dropping the deferred entry.
        bctx->write_raw(base_off, dst, total_f32_bytes);
        bctx->record_write(base_off, dst, total_f32_bytes, false);
    }
    return true;
}

bool materialize_deferred_head_direct(const PendingLogitsEntry& entry, void* dst, size_t offset, size_t size) {
    if (!entry.backend_ctx) return false;
    auto& ctx = *entry.backend_ctx;
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    auto* wbuf0 = find_buffer(entry.wbuf_handle);
    if (!rt || !wbuf0) return false;

    const size_t total_elems = static_cast<size_t>(entry.n_outputs) * entry.vocab_size;
    const size_t total_f32_bytes = total_elems * sizeof(float);
    if (offset > total_f32_bytes || size > total_f32_bytes - offset) return false;
    if (size == 0) return true;

    const bool aligned = (offset % sizeof(float)) == 0 && (size % sizeof(float)) == 0 &&
                         (reinterpret_cast<uintptr_t>(dst) % alignof(float)) == 0;
    const bool full_direct = aligned && offset == 0 && size == total_f32_bytes;
    if (!full_direct) {
        ctx.host_f32_out.resize(total_elems);
    }
    float* dst_f32_base = full_direct ? static_cast<float*>(dst) : ctx.host_f32_out.data();

    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            buf.zero();
            rt->sync_all();
        }
    };

    const uint32_t head_chunk_max = 256u;
    const uint64_t h_hash = entry.structural_hash ^ 0x48454144ULL;

    for (uint32_t o0 = 0; o0 < entry.n_outputs; o0 += head_chunk_max) {
        const uint32_t cur_o = std::min(head_chunk_max, entry.n_outputs - o0);
        const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * entry.hidden_size * sizeof(uint16_t), 4096u);
        const size_t norm_off = in_bytes;
        ensure_ion(ctx.neuron_ion, in_bytes * 2u);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * entry.vocab_size * sizeof(uint16_t));

        if (ctx.head_plan.M != cur_o || ctx.head_plan.weight_hash != h_hash) {
            OutputHeadConfig hc;
            hc.M = cur_o;
            hc.hidden_size = entry.hidden_size;
            hc.vocab_size = entry.vocab_size;
            hc.lm_head_bits = entry.lm_head_bits;
            hc.group_size = entry.lm_head_gs;
            hc.lm_head_sym_zp = entry.lm_head_sym_zp;
            hc.rms_eps = entry.output_norm_eps;
            hc.has_output_bias = entry.has_output_bias;
            hc.tag_input = kTagActNeuron;
            hc.offset_input = 0;
            hc.tag_norm_tmp = kTagActNeuron;
            hc.offset_norm_tmp = norm_off;
            hc.tag_head_weights = kTagLayerWeights;
            hc.offset_output_norm_w = entry.output_norm_w_off;
            if (entry.lm_head_is_f16) {
                hc.tag_lm_head_w = 19u;
                hc.offset_lm_head_w = 0;
                hc.offset_lm_head_q = 0;
            } else {
                hc.offset_lm_head_w = entry.lm_head_w_off;
                hc.offset_lm_head_q = entry.lm_head_q_off;
            }
            if (entry.has_output_bias) hc.offset_output_b = entry.output_b_off;
            hc.tag_logits = kTagLogitsOut;
            hc.offset_logits = 0;
            hc.logit_scale = entry.logit_scale;
            hc.logit_softcap = entry.logit_softcap;
            auto hcmd = jit_output_head_4core(hc, rt->num_cores(), rt->core_start());
            ctx.head_plan.cmd = detail::StaticProgram::upload(*rt, hcmd, ctx.opt_mmap_ion);
            ctx.head_plan.M = cur_o;
            ctx.head_plan.hidden_size = entry.hidden_size;
            ctx.head_plan.vocab_size = entry.vocab_size;
            ctx.head_plan.weight_hash = h_hash;
        }

        ctx.neuron_ion.upload(
            ctx.pending_hidden_bf16.data() + static_cast<size_t>(o0) * entry.hidden_size,
            static_cast<size_t>(cur_o) * entry.hidden_size * sizeof(uint16_t), 0);

        MultiFullnetRequest hreq;
        hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        VisionHalfPackHandle head_half_pack;
        if (entry.lm_head_is_f16) {
            const std::vector<HalfProjection> head_part = {{
                entry.lm_head_w_off, 0ULL, entry.vocab_size, entry.hidden_size,
            }};
            head_half_pack = pack_vision_half_cached(*wbuf0, *rt, head_part, ctx.opt_mmap_ion);
            if (!head_half_pack.dev_addr) return false;
            hreq.inputs.push_back({head_half_pack.dev_addr, make_tagged_addr(/*tag=*/19u, 0), 0});
        }
        hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        ctx.head_plan.cmd.fill_request(hreq);
        rt->launch_sync(hreq);
        ctx.stats.multi_fullnet_launches++;

        const uint16_t* mapped_logits = ctx.opt_mmap_ion
                                            ? static_cast<const uint16_t*>(ctx.logits_ion.map())
                                            : nullptr;
        const size_t chunk_elems = static_cast<size_t>(cur_o) * entry.vocab_size;
        if (mapped_logits) {
            ctx.logits_ion.invalidate(0, chunk_elems * sizeof(uint16_t));
            bf16_to_f32_vec(mapped_logits,
                            dst_f32_base + static_cast<size_t>(o0) * entry.vocab_size,
                            chunk_elems);
        } else {
            ctx.host_bf16_out.resize(chunk_elems);
            ctx.logits_ion.download(ctx.host_bf16_out.data(),
                                    chunk_elems * sizeof(uint16_t), 0);
            bf16_to_f32_vec(ctx.host_bf16_out.data(),
                            dst_f32_base + static_cast<size_t>(o0) * entry.vocab_size,
                            chunk_elems);
        }
    }

    ctx.pending_head_unconsumed = false;
    ctx.stats.lazy_head_materialized++;
    if (!full_direct) {
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(ctx.host_f32_out.data()) + offset, size);
    }
    return true;
}

} // namespace cv84x6::backend
