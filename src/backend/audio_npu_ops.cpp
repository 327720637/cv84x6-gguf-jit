#include "audio_npu_ops.hpp"

#ifdef CV84X6_ENABLE_BMLIB

#include "buffer.hpp"
#include "common.hpp"
#include "conformer.hpp"
#include "conformer_state.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "device.hpp"
#include "fallback_view.hpp"
#include "static_program.hpp"
#include "tensor.hpp"
#include "weights.hpp"
#include "workers.hpp"
#include "cv84x6/jit_audio_encdec.hpp"
#include "cv84x6/jit_bidir_shortconv.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cv84x6::backend {
namespace {

constexpr size_t kMaxAudioNpuPrograms = 256u;
constexpr uint64_t kMinQuantLinearElements = 262144ULL; // 512x512 threshold
constexpr uint64_t kMinFloatLinearElements = 131072ULL; // e.g. [768, 738], [1024, 40980]

constexpr uint8_t kTagIn = 4u;
constexpr uint8_t kTagOut = 5u;
constexpr uint8_t kTagScale = 6u;
constexpr uint8_t kTagWeight = 7u;

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return ((v + a - 1u) / a) * a;
}

inline uint64_t mix_hash(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

struct LazyDq2Weight {
    IonBuffer ion;
    uint64_t q_off = 0;
    uint64_t clear_epoch = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    ggml_type orig_type = GGML_TYPE_COUNT;
    uint32_t weight_bits = 0;
    uint32_t group_size = 0;
    uint16_t sym_zp_bf16 = 0;
};

struct LazyBf16Weight {
    IonBuffer ion;
    uint64_t clear_epoch = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t K_pad = 0;
    uint32_t N_pad = 0;
    ggml_type orig_type = GGML_TYPE_COUNT;
};

struct AudioNpuBufferState {
    std::mutex mu;
    IonBuffer scratch_ion;
    std::unordered_map<uint64_t, detail::StaticProgram> prog_cache;
    std::deque<uint64_t> prog_lru;
    std::unordered_map<uint64_t, LazyDq2Weight> lazy_weights;
    std::unordered_map<uint64_t, LazyBf16Weight> lazy_bf16_weights;
    MultiFullnetRequest req;

    IonBuffer& ensure_scratch(BareRuntime& rt, size_t need_bytes, bool mmap) {
        const size_t aligned = align_up_sz(std::max<size_t>(need_bytes, 4096u), 4096u);
        if (!scratch_ion.valid() || scratch_ion.size() < aligned) {
            rt.sync_if_inflight();
            scratch_ion = rt.alloc_ion(aligned);
            if (mmap) scratch_ion.map();
        }
        return scratch_ion;
    }

    template <typename EmitFn>
    detail::StaticProgram& get_or_build_program(BareRuntime& rt, uint64_t key, bool mmap, EmitFn&& emit_fn) {
        auto it = prog_cache.find(key);
        if (it != prog_cache.end()) return it->second;
        if (prog_cache.size() >= kMaxAudioNpuPrograms && !prog_lru.empty()) {
            rt.sync_if_inflight();
            prog_cache.erase(prog_lru.front());
            prog_lru.pop_front();
        }
        MultiCoreCmdBuffer cmd(rt.topology());
        emit_fn(cmd);
        cmd.finalize();
        auto ins = prog_cache.emplace(key, detail::StaticProgram::upload(rt, cmd, mmap));
        prog_lru.push_back(key);
        return ins.first->second;
    }
};

std::shared_ptr<AudioNpuBufferState> get_or_create_audio_npu_state(BufferContext* bctx) {
    std::lock_guard<std::mutex> lk(bctx->mu);
    if (!bctx->audio_npu_state) {
        bctx->audio_npu_state = std::make_shared<AudioNpuBufferState>();
    }
    return std::static_pointer_cast<AudioNpuBufferState>(bctx->audio_npu_state);
}

bool valid_dq2_dims(uint32_t K, uint32_t N, uint32_t bits, uint32_t group_size, uint16_t sym_zp) noexcept {
    if (K == 0 || N == 0 || group_size == 0) return false;
    if ((K % group_size) != 0) return false;
    if ((bits == 5u || bits == 6u) && (K % 128u) != 0) return false;
    if (bits != 4u && bits != 5u && bits != 6u && bits != 8u) return false;
    (void)sym_zp;
    return true;
}

void upload_bf16_slice(IonBuffer& ion, uint64_t off, const uint16_t* src, size_t n, bool mmap) {
    if (n == 0) return;
    const size_t bytes = n * sizeof(uint16_t);
    uint8_t* mapped = (mmap && ion.valid()) ? static_cast<uint8_t*>(ion.map()) : nullptr;
    if (mapped) {
        std::memcpy(mapped + off, src, bytes);
        ion.flush(static_cast<size_t>(off), bytes);
    } else {
        ion.upload(src, bytes, static_cast<size_t>(off));
    }
}

void upload_f32_as_bf16_slice(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
    if (n == 0) return;
    const size_t bytes = n * sizeof(uint16_t);
    uint8_t* mapped = (mmap && ion.valid()) ? static_cast<uint8_t*>(ion.map()) : nullptr;
    if (mapped) {
        f32_to_bf16_vec(src, reinterpret_cast<uint16_t*>(mapped + off), n);
        ion.flush(static_cast<size_t>(off), bytes);
    } else {
        std::vector<uint16_t> tmp(n);
        f32_to_bf16_vec(src, tmp.data(), n);
        ion.upload(tmp.data(), bytes, static_cast<size_t>(off));
    }
}

void download_bf16_as_f32_slice(IonBuffer& ion, uint64_t off, float* dst, size_t n, bool mmap) {
    if (n == 0) return;
    const size_t bytes = n * sizeof(uint16_t);
    const uint8_t* mapped = (mmap && ion.valid()) ? static_cast<const uint8_t*>(ion.map()) : nullptr;
    if (mapped) {
        ion.invalidate(static_cast<size_t>(off), bytes);
        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(mapped + off), dst, n);
    } else {
        std::vector<uint16_t> tmp(n);
        ion.download(tmp.data(), bytes, static_cast<size_t>(off));
        bf16_to_f32_vec(tmp.data(), dst, n);
    }
}

} // namespace

bool try_execute_mul_mat_id_npu(const ggml_tensor* node) {
    if (!node || !node->src[0] || !node->src[1] || !node->src[2]) return false;
    const ggml_tensor* tw = node->src[0]; // [K, N, E]
    const ggml_tensor* tx = node->src[1]; // [K, x_ne1, M]
    if (tw->view_src != nullptr) return false;
    if (!tw->buffer || ggml_backend_buffer_is_host(tw->buffer)) return false;

    BufferContext* w_bctx = find_buffer(tw->buffer);
    if (!w_bctx || !w_bctx->dev_ctx || !w_bctx->ion.valid()) return false;
    BareRuntime* rt = w_bctx->dev_ctx->ensure_runtime();
    if (!rt) return false;

    RepackedTensorInfo meta;
    {
        std::lock_guard<std::mutex> lk(w_bctx->mu);
        auto it = w_bctx->repacked_map.find(w_bctx->offset_of(tw));
        if (it == w_bctx->repacked_map.end()) return false;
        meta = it->second;
    }

    const uint32_t K = static_cast<uint32_t>(tw->ne[0]);
    const uint32_t N = static_cast<uint32_t>(tw->ne[1]);
    const uint32_t E = static_cast<uint32_t>(tw->ne[2]);
    const size_t top_k = static_cast<size_t>(node->ne[1]);
    const size_t M = static_cast<size_t>(node->ne[2]);
    const size_t x_ne1 = static_cast<size_t>(tx->ne[1]);
    if (K != meta.K || N != meta.N || E != meta.E || M == 0 || top_k == 0) return false;
    if (!valid_dq2_dims(K, N, meta.weight_bits, meta.group_size, meta.sym_zp_bf16)) return false;

    const auto& topo = rt->topology();
    const uint32_t num_cores = topo.num_cores;
    const bool sliced = meta.moe_sliced.enabled();
    const auto& sl = meta.moe_sliced;
    if (sliced) {
        if (sl.slice_n == 0 || sl.n_slices == 0 || (sl.n_slices % num_cores) != 0) return false;
        if (sl.n_slices * sl.slice_n != N) return false;
        if (sl.p1_kb > 0 && sl.w1_base < sl.w0_base) return false;
    } else if (meta.expert_stride == 0 && E > 1u) {
        return false;
    }

    // Optional expert scale tensor (node->src[3])
    std::vector<float> scale_as;
    bool per_expert_scale = false;
    if (node->src[3] != nullptr) {
        scale_as = fetch_tensor_as_f32_flat(node->src[3]);
        if (scale_as.size() == E) {
            per_expert_scale = true;
        } else if (scale_as.size() != 1u) {
            return false;
        }
    }

    const auto ids = fetch_tensor_i64_flat(node->src[2]);
    if (ids.size() < M * top_k) return false;

    struct ExpertBatch {
        uint32_t eid = 0;
        std::vector<size_t> pairs; // pair = m * top_k + s
    };
    std::vector<ExpertBatch> batches;
    std::vector<int32_t> eid_to_batch(E, -1);
    for (size_t pair = 0; pair < M * top_k; ++pair) {
        const int64_t eid = ids[pair];
        if (eid == -1) continue;
        if (eid < 0 || static_cast<size_t>(eid) >= E) return false;
        int32_t bi = eid_to_batch[static_cast<size_t>(eid)];
        if (bi < 0) {
            bi = static_cast<int32_t>(batches.size());
            eid_to_batch[static_cast<size_t>(eid)] = bi;
            batches.push_back(ExpertBatch{static_cast<uint32_t>(eid), {}});
        }
        batches[static_cast<size_t>(bi)].pairs.push_back(pair);
    }

    // Check lane-major single-K requirement before allocating scratch or launching.
    if (sliced && sl.lane_major) {
        for (const auto& b : batches) {
            Dq2MatMulConfig probe;
            probe.M = static_cast<uint32_t>(b.pairs.size());
            probe.K = K;
            probe.N = num_cores * sl.slice_n;
            probe.weight_bits = meta.weight_bits;
            probe.group_size = meta.group_size;
            probe.sym_zp_bf16 = meta.sym_zp_bf16;
            probe.weight_per_core_sliced = true;
            probe.weight_lane_major_slice_n = sl.slice_n;
            if (plan_dq2_matmul_tiling(probe, num_cores).tk != K) return false;
        }
    }

    rt->sync_if_inflight();

    DirectTensorView xv, dv;
    const bool direct_x = tx->type == GGML_TYPE_F32 && ggml_is_contiguous(tx) &&
                          DirectTensorView::try_bind(tx, false, xv);
    const bool direct_d = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, true, dv) &&
                          (!direct_x || !DirectTensorView::overlaps(xv, dv));
    std::vector<float> x_own, out_own;
    const float* xp = nullptr;
    if (direct_x) {
        xv.prepare_read();
        xp = reinterpret_cast<const float*>(xv.ptr);
    } else {
        x_own = fetch_tensor_as_f32_flat(tx);
        xp = x_own.data();
    }

    float* out_p = nullptr;
    if (direct_d) {
        dv.prepare_write();
        out_p = reinterpret_cast<float*>(dv.ptr);
        std::memset(out_p, 0, M * top_k * N * sizeof(float));
    } else {
        out_own.assign(M * top_k * N, 0.0f);
        out_p = out_own.data();
    }

    if (batches.empty()) {
        if (direct_d) dv.commit_write();
        else store_f32_to_tensor(node, out_own);
        return true;
    }

    auto state = get_or_create_audio_npu_state(w_bctx);
    std::lock_guard<std::mutex> st_lk(state->mu);
    const bool mmap = w_bctx->dev_ctx->supports_mmap() && !env_flag("CV84X6_NO_MMAP_ION");

    // Layout 256B-aligned input & output regions for every active expert batch in scratch_ion.
    std::vector<uint64_t> in_offs(batches.size(), 0);
    std::vector<uint64_t> out_offs(batches.size(), 0);
    size_t cursor = 0;
    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const size_t m_cnt = batches[bi].pairs.size();
        in_offs[bi] = cursor;
        cursor += align_up_sz(m_cnt * K * sizeof(uint16_t), 256u);
    }
    const size_t total_in_bytes = cursor;
    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const size_t m_cnt = batches[bi].pairs.size();
        out_offs[bi] = cursor;
        cursor += align_up_sz(m_cnt * N * sizeof(uint16_t), 256u);
    }
    const size_t total_scratch = cursor;

    IonBuffer& scratch = state->ensure_scratch(*rt, total_scratch, mmap);
    uint8_t* scratch_mapped = mmap ? static_cast<uint8_t*>(scratch.map()) : nullptr;

    // Pack BF16 inputs per active expert and flush once.
    if (scratch_mapped) {
        for (size_t bi = 0; bi < batches.size(); ++bi) {
            uint16_t* dst_in = reinterpret_cast<uint16_t*>(scratch_mapped + in_offs[bi]);
            const auto& pairs = batches[bi].pairs;
            for (size_t r = 0; r < pairs.size(); ++r) {
                const size_t pair = pairs[r];
                const size_t m = pair / top_k;
                const size_t s = pair % top_k;
                const size_t xs = s % x_ne1;
                f32_to_bf16_vec(xp + (m * x_ne1 + xs) * K, dst_in + r * K, K);
            }
        }
        scratch.flush(0, total_in_bytes);
    } else {
        std::vector<uint16_t> tmp_in;
        for (size_t bi = 0; bi < batches.size(); ++bi) {
            const auto& pairs = batches[bi].pairs;
            tmp_in.resize(pairs.size() * K);
            for (size_t r = 0; r < pairs.size(); ++r) {
                const size_t pair = pairs[r];
                const size_t m = pair / top_k;
                const size_t s = pair % top_k;
                const size_t xs = s % x_ne1;
                f32_to_bf16_vec(xp + (m * x_ne1 + xs) * K, tmp_in.data() + r * K, K);
            }
            upload_bf16_slice(scratch, in_offs[bi], tmp_in.data(), tmp_in.size(), false);
        }
    }

    const uint64_t topo_key = (static_cast<uint64_t>(topo.core_start) << 8) | num_cores;
    const uint64_t w_ion_base = w_bctx->ion.device_addr();
    const uint64_t sc_ion_base = scratch.device_addr();

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const uint32_t eid = batches[bi].eid;
        const uint32_t m_cnt = static_cast<uint32_t>(batches[bi].pairs.size());

        uint64_t w0_addr = 0;
        uint64_t w1_addr = 0;
        uint64_t q_addr = 0;
        if (sliced) {
            w0_addr = w_ion_base + sl.w0_base + static_cast<uint64_t>(eid) * sl.w0_exp_stride;
            if (sl.p1_kb > 0) {
                w1_addr = w_ion_base + sl.w1_base + static_cast<uint64_t>(eid) * sl.w1_exp_stride;
            }
            q_addr = w_ion_base + sl.q_base + static_cast<uint64_t>(eid) * sl.q_exp_stride;
        } else {
            w0_addr = w_ion_base + meta.w_offset + static_cast<uint64_t>(eid) * meta.expert_stride;
            q_addr = w_ion_base + meta.q_offset + static_cast<uint64_t>(eid) * meta.expert_stride;
        }

        const uint64_t w_base = w0_addr & ~255ULL;
        const uint64_t w_rem = w0_addr & 255ULL;
        const uint64_t whi_rel = (sliced && sl.p1_kb > 0) ? (w1_addr - w_base) : 0ULL;
        const uint64_t q_base = q_addr & ~255ULL;
        const uint64_t q_rem = q_addr & 255ULL;

        uint64_t pk = mix_hash(0xA0D10E01ULL, topo_key);
        pk = mix_hash(pk, (static_cast<uint64_t>(m_cnt) << 32) | K);
        pk = mix_hash(pk, (static_cast<uint64_t>(N) << 32) | (static_cast<uint64_t>(meta.weight_bits) << 16) |
                              (static_cast<uint64_t>(meta.group_size) << 4) | (sliced ? 1ULL : 0ULL) |
                              ((sliced && sl.lane_major) ? 2ULL : 0ULL));
        pk = mix_hash(pk, (static_cast<uint64_t>(meta.sym_zp_bf16) << 32) | (w_rem << 16) | q_rem);
        if (sliced) {
            pk = mix_hash(pk, (static_cast<uint64_t>(sl.n_slices) << 32) | sl.slice_n);
            pk = mix_hash(pk, sl.w0_slice_stride);
            pk = mix_hash(pk, sl.q_slice_stride);
            if (sl.p1_kb > 0) {
                pk = mix_hash(pk, whi_rel);
                pk = mix_hash(pk, sl.w1_slice_stride);
            }
        }

        auto& prog = state->get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
            if (sliced) {
                const uint32_t passes = sl.n_slices / num_cores;
                if (passes > 1u) cmd.emit_all_cores_barrier(0x18);
                for (uint32_t p = 0; p < passes; ++p) {
                    const uint32_t s_base = p * num_cores;
                    Dq2MatMulConfig mm;
                    mm.M = m_cnt;
                    mm.K = K;
                    mm.N = num_cores * sl.slice_n;
                    mm.weight_bits = meta.weight_bits;
                    mm.group_size = meta.group_size;
                    mm.sym_zp_bf16 = meta.sym_zp_bf16;
                    mm.tag_input = kTagIn;
                    mm.offset_input = 0;
                    mm.tag_output = kTagOut;
                    mm.offset_output = 0;
                    mm.tag_scale_zp = kTagScale;
                    mm.offset_scale_zp = q_rem + static_cast<uint64_t>(s_base) * sl.q_slice_stride;
                    mm.tag_weight = kTagWeight;
                    mm.offset_weight = w_rem + static_cast<uint64_t>(s_base) * sl.w0_slice_stride;
                    if (sl.p1_kb > 0) {
                        mm.offset_weight_hi = whi_rel + static_cast<uint64_t>(s_base) * sl.w1_slice_stride;
                    }
                    mm.weight_per_core_sliced = true;
                    mm.weight_lane_major_slice_n = sl.lane_major ? sl.slice_n : 0u;
                    mm.weight_core_stride = sl.w0_slice_stride;
                    mm.weight_hi_core_stride = sl.w1_slice_stride;
                    mm.scale_core_stride = sl.q_slice_stride;
                    mm.out_n_stride = N;
                    mm.out_n_offset = s_base * sl.slice_n;
                    mm.emit_barriers = (passes == 1u);
                    emit_dq2_matmul_4core(cmd, mm);
                }
                if (passes > 1u) cmd.emit_all_cores_barrier(0x18);
            } else {
                Dq2MatMulConfig mm;
                mm.M = m_cnt;
                mm.K = K;
                mm.N = N;
                mm.weight_bits = meta.weight_bits;
                mm.group_size = meta.group_size;
                mm.sym_zp_bf16 = meta.sym_zp_bf16;
                mm.tag_input = kTagIn;
                mm.offset_input = 0;
                mm.tag_output = kTagOut;
                mm.offset_output = 0;
                mm.tag_scale_zp = kTagScale;
                mm.offset_scale_zp = q_rem;
                mm.tag_weight = kTagWeight;
                mm.offset_weight = w_rem;
                mm.emit_barriers = true;
                emit_dq2_matmul_4core(cmd, mm);
            }
        });

        MultiFullnetRequest& req = state->req;
        req.reset_keep_capacity();
        req.inputs.push_back({sc_ion_base + in_offs[bi], make_tagged_addr(kTagIn, 0), 0});
        req.inputs.push_back({w_base, make_tagged_addr(kTagWeight, 0), 0});
        req.inputs.push_back({q_base, make_tagged_addr(kTagScale, 0), 0});
        req.outputs.push_back({sc_ion_base + out_offs[bi], make_tagged_addr(kTagOut, 0), 0});
        prog.fill_request(req);
        rt->launch_async(req);
    }

    rt->sync();

    // Scatter BF16 outputs back to F32 dst (applying optional per-expert scale).
    const size_t total_out_bytes = total_scratch - total_in_bytes;
    if (scratch_mapped) {
        scratch.invalidate(total_in_bytes, total_out_bytes);
        for (size_t bi = 0; bi < batches.size(); ++bi) {
            const uint16_t* src_out = reinterpret_cast<const uint16_t*>(scratch_mapped + out_offs[bi]);
            const auto& pairs = batches[bi].pairs;
            const float sc = scale_as.empty()
                                 ? 1.0f
                                 : (per_expert_scale ? scale_as[batches[bi].eid] : scale_as[0]);
            for (size_t r = 0; r < pairs.size(); ++r) {
                float* ym = out_p + pairs[r] * N;
                bf16_to_f32_vec(src_out + r * N, ym, N);
                if (sc != 1.0f) {
                    for (size_t c = 0; c < N; ++c) ym[c] *= sc;
                }
            }
        }
    } else {
        std::vector<float> tmp_out;
        for (size_t bi = 0; bi < batches.size(); ++bi) {
            const auto& pairs = batches[bi].pairs;
            tmp_out.resize(pairs.size() * N);
            download_bf16_as_f32_slice(scratch, out_offs[bi], tmp_out.data(), tmp_out.size(), false);
            const float sc = scale_as.empty()
                                 ? 1.0f
                                 : (per_expert_scale ? scale_as[batches[bi].eid] : scale_as[0]);
            for (size_t r = 0; r < pairs.size(); ++r) {
                float* ym = out_p + pairs[r] * N;
                if (sc == 1.0f) {
                    std::memcpy(ym, tmp_out.data() + r * N, N * sizeof(float));
                } else {
                    const float* sr = tmp_out.data() + r * N;
                    for (size_t c = 0; c < N; ++c) ym[c] = sr[c] * sc;
                }
            }
        }
    }

    if (direct_d) dv.commit_write();
    else store_f32_to_tensor(node, out_own);
    return true;
}

bool try_execute_quant_linear_npu(const ggml_tensor* node) {
    if (!node || !node->src[0] || !node->src[1]) return false;
    const ggml_tensor* tw = node->src[0];
    const ggml_tensor* tx = node->src[1];
    if (tw->view_src != nullptr || !is_repackable_weight(tw) || !ggml_is_contiguous(tw)) return false;
    if (tw->ne[2] != 1 || tw->ne[3] != 1) return false;
    if (!tw->buffer || ggml_backend_buffer_is_host(tw->buffer)) return false;

    const uint32_t K = static_cast<uint32_t>(tw->ne[0]);
    const uint32_t N = static_cast<uint32_t>(tw->ne[1]);
    if (static_cast<uint64_t>(K) * N < kMinQuantLinearElements) return false;

    const uint64_t m_total64 = static_cast<uint64_t>(tx->ne[1]) * tx->ne[2] * tx->ne[3];
    if (m_total64 == 0 || m_total64 > UINT32_MAX) return false;
    const uint32_t M_total = static_cast<uint32_t>(m_total64);

    BufferContext* w_bctx = find_buffer(tw->buffer);
    if (!w_bctx || !w_bctx->dev_ctx || !w_bctx->ion.valid()) return false;
    BareRuntime* rt = w_bctx->dev_ctx->ensure_runtime();
    if (!rt) return false;

    const bool mmap = w_bctx->dev_ctx->supports_mmap() && !env_flag("CV84X6_NO_MMAP_ION");
    const uint64_t w_off = w_bctx->offset_of(tw);
    const uint64_t cur_epoch = w_bctx->clear_epoch.load(std::memory_order_acquire);

    bool have_repacked = false;
    uint64_t w_addr = 0;
    uint64_t q_addr = 0;
    uint32_t weight_bits = 0;
    uint32_t group_size = 0;
    uint16_t sym_zp_bf16 = 0;

    {
        std::lock_guard<std::mutex> lk(w_bctx->mu);
        auto it = w_bctx->repacked_map.find(w_off);
        if (it != w_bctx->repacked_map.end() && it->second.E == 1u &&
            it->second.K == K && it->second.N == N) {
            const auto& rm = it->second;
            w_addr = w_bctx->ion.device_addr() + rm.w_offset;
            q_addr = w_bctx->ion.device_addr() + rm.q_offset;
            weight_bits = rm.weight_bits;
            group_size = rm.group_size;
            sym_zp_bf16 = rm.sym_zp_bf16;
            have_repacked = true;
        }
    }

    auto state = get_or_create_audio_npu_state(w_bctx);
    std::lock_guard<std::mutex> st_lk(state->mu);

    if (!have_repacked) {
        // Lazily repack static USAGE_ANY quantized weight once into buffer-owned RAII ION.
        if (tw->op != GGML_OP_NONE) return false;
        GgmlType gt{};
        if (!map_ggml_quant_type(tw->type, gt)) return false;

        auto lit = state->lazy_weights.find(w_off);
        if (lit == state->lazy_weights.end() ||
            lit->second.clear_epoch != cur_epoch ||
            lit->second.K != K || lit->second.N != N ||
            lit->second.orig_type != tw->type) {
            const size_t raw_bytes = ggml_nbytes(tw);
            std::vector<uint8_t> raw_owned;
            const uint8_t* raw_ptr = nullptr;
            bool has_shadow = false;
            {
                std::lock_guard<std::mutex> lk(w_bctx->mu);
                has_shadow = (w_bctx->host_shadows.find(w_off) != w_bctx->host_shadows.end());
            }
            if (!has_shadow && mmap && w_off + raw_bytes <= w_bctx->ion.size()) {
                const uint8_t* sp = static_cast<const uint8_t*>(w_bctx->ion.map());
                if (sp) {
                    w_bctx->ion.invalidate(static_cast<size_t>(w_off), raw_bytes);
                    raw_ptr = sp + w_off;
                }
            }
            if (!raw_ptr) {
                raw_owned = fetch_tensor_bytes(tw);
                if (raw_owned.size() < raw_bytes) return false;
                raw_ptr = raw_owned.data();
            }

            GgufTensorInfo info;
            info.name = tw->name;
            info.ndim = 2;
            info.gguf_dims = {K, N};
            info.shape = {N, K};
            info.type = gt;
            info.nbytes = raw_bytes;
            info.data = raw_ptr;
            RepackOptions ropts;
            ropts.compact_sym_scale = !env_flag("CV84X6_DISABLE_SYM_SCALE_2B");
            Dq2PackedWeight packed =
                repack_tensor_to_dq2_parallel(info, static_cast<int>(detail::WorkerPool::host_workers()), ropts);
            if (!valid_dq2_dims(K, N, packed.weight_bits, packed.group_size, packed.sym_zp_bf16)) return false;

            const size_t w_sz = packed.weights.size();
            const size_t q_sz = packed.has_sym_scale_2b()
                                    ? (packed.scale_bf16.size() * sizeof(uint16_t))
                                    : (packed.scale_zp.size() * sizeof(uint32_t));
            const size_t q_off = align_up_sz(w_sz, 256u);
            const size_t alloc_sz = align_up_sz(q_off + q_sz, 4096u);
            IonBuffer w_ion = rt->alloc_ion(alloc_sz);
            uint8_t* wp = mmap ? static_cast<uint8_t*>(w_ion.map()) : nullptr;
            if (wp) {
                std::memcpy(wp, packed.weights.data(), w_sz);
                if (packed.has_sym_scale_2b()) {
                    std::memcpy(wp + q_off, packed.scale_bf16.data(), q_sz);
                } else {
                    std::memcpy(wp + q_off, packed.scale_zp.data(), q_sz);
                }
                w_ion.flush(0, q_off + q_sz);
            } else {
                w_ion.upload(packed.weights.data(), w_sz, 0);
                if (packed.has_sym_scale_2b()) {
                    w_ion.upload(packed.scale_bf16.data(), q_sz, q_off);
                } else {
                    w_ion.upload(packed.scale_zp.data(), q_sz, q_off);
                }
            }

            LazyDq2Weight entry;
            entry.ion = std::move(w_ion);
            entry.q_off = q_off;
            entry.clear_epoch = cur_epoch;
            entry.K = K;
            entry.N = N;
            entry.orig_type = tw->type;
            entry.weight_bits = packed.weight_bits;
            entry.group_size = packed.group_size;
            entry.sym_zp_bf16 = packed.sym_zp_bf16;
            lit = state->lazy_weights.insert_or_assign(w_off, std::move(entry)).first;
        }
        const auto& e = lit->second;
        w_addr = e.ion.device_addr();
        q_addr = e.ion.device_addr() + e.q_off;
        weight_bits = e.weight_bits;
        group_size = e.group_size;
        sym_zp_bf16 = e.sym_zp_bf16;
    }

    if (!valid_dq2_dims(K, N, weight_bits, group_size, sym_zp_bf16)) return false;

    rt->sync_if_inflight();

    DirectTensorView xv, dv;
    const bool direct_x = tx->type == GGML_TYPE_F32 && ggml_is_contiguous(tx) &&
                          DirectTensorView::try_bind(tx, false, xv);
    const bool direct_d = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, true, dv) &&
                          (!direct_x || !DirectTensorView::overlaps(xv, dv));
    std::vector<float> x_own, out_own;
    const float* xp = nullptr;
    if (direct_x) {
        xv.prepare_read();
        xp = reinterpret_cast<const float*>(xv.ptr);
    } else {
        x_own = fetch_tensor_as_f32_flat(tx);
        xp = x_own.data();
    }

    const size_t in_elems = static_cast<size_t>(M_total) * K;
    const size_t out_elems = static_cast<size_t>(M_total) * N;
    const size_t out_off = align_up_sz(in_elems * sizeof(uint16_t), 256u);
    const size_t total_scratch = out_off + align_up_sz(out_elems * sizeof(uint16_t), 256u);

    IonBuffer& scratch = state->ensure_scratch(*rt, total_scratch, mmap);
    upload_f32_as_bf16_slice(scratch, 0, xp, in_elems, mmap);

    const uint64_t w_base = w_addr & ~255ULL;
    const uint64_t w_rem = w_addr & 255ULL;
    const uint64_t q_base = q_addr & ~255ULL;
    const uint64_t q_rem = q_addr & 255ULL;

    const auto& topo = rt->topology();
    const uint64_t topo_key = (static_cast<uint64_t>(topo.core_start) << 8) | topo.num_cores;
    uint64_t pk = mix_hash(0xA0D10D02ULL, topo_key);
    pk = mix_hash(pk, (static_cast<uint64_t>(M_total) << 32) | K);
    pk = mix_hash(pk, (static_cast<uint64_t>(N) << 32) | (static_cast<uint64_t>(weight_bits) << 16) |
                          (static_cast<uint64_t>(group_size) << 4));
    pk = mix_hash(pk, (static_cast<uint64_t>(sym_zp_bf16) << 32) | (w_rem << 16) | q_rem);

    auto& prog = state->get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        Dq2MatMulConfig mm;
        mm.M = M_total;
        mm.K = K;
        mm.N = N;
        mm.weight_bits = weight_bits;
        mm.group_size = group_size;
        mm.sym_zp_bf16 = sym_zp_bf16;
        mm.tag_input = kTagIn;
        mm.offset_input = 0;
        mm.tag_output = kTagOut;
        mm.offset_output = 0;
        mm.tag_scale_zp = kTagScale;
        mm.offset_scale_zp = q_rem;
        mm.tag_weight = kTagWeight;
        mm.offset_weight = w_rem;
        mm.emit_barriers = true;
        emit_dq2_matmul_4core(cmd, mm);
    });

    MultiFullnetRequest& req = state->req;
    req.reset_keep_capacity();
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagIn, 0), 0});
    req.inputs.push_back({w_base, make_tagged_addr(kTagWeight, 0), 0});
    req.inputs.push_back({q_base, make_tagged_addr(kTagScale, 0), 0});
    req.outputs.push_back({scratch.device_addr() + out_off, make_tagged_addr(kTagOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    rt->sync();

    if (direct_d) {
        dv.prepare_write();
        download_bf16_as_f32_slice(scratch, out_off, reinterpret_cast<float*>(dv.ptr), out_elems, mmap);
        dv.commit_write();
    } else {
        out_own.resize(out_elems);
        download_bf16_as_f32_slice(scratch, out_off, out_own.data(), out_elems, mmap);
        store_f32_to_tensor(node, out_own);
    }
    return true;
}

bool try_execute_float_linear_npu(const ggml_tensor* node) {
    if (!node || !node->src[0] || !node->src[1]) return false;
    const ggml_tensor* tw = node->src[0];
    const ggml_tensor* tx = node->src[1];
    if (tw->view_src != nullptr || tw->op != GGML_OP_NONE || !ggml_is_contiguous(tw)) return false;
    if (tw->type != GGML_TYPE_F16 && tw->type != GGML_TYPE_BF16 && tw->type != GGML_TYPE_F32) return false;
    if (tw->ne[2] != 1 || tw->ne[3] != 1) return false;
    if (!tw->buffer || ggml_backend_buffer_is_host(tw->buffer)) return false;

    const uint32_t K = static_cast<uint32_t>(tw->ne[0]);
    const uint32_t N = static_cast<uint32_t>(tw->ne[1]);
    if (K == 0 || N == 0 || static_cast<uint64_t>(K) * N < kMinFloatLinearElements) return false;

    const uint64_t m_total64 = static_cast<uint64_t>(tx->ne[1]) * tx->ne[2] * tx->ne[3];
    if (m_total64 == 0 || m_total64 > UINT32_MAX) return false;
    const uint32_t M_total = static_cast<uint32_t>(m_total64);

    BufferContext* w_bctx = find_buffer(tw->buffer);
    if (!w_bctx || !w_bctx->dev_ctx || !w_bctx->ion.valid()) return false;
    BareRuntime* rt = w_bctx->dev_ctx->ensure_runtime();
    if (!rt) return false;

    const bool mmap = w_bctx->dev_ctx->supports_mmap() && !env_flag("CV84X6_NO_MMAP_ION");
    const uint64_t w_off = w_bctx->offset_of(tw);
    const uint64_t cur_epoch = w_bctx->clear_epoch.load(std::memory_order_acquire);

    auto state = get_or_create_audio_npu_state(w_bctx);
    std::lock_guard<std::mutex> st_lk(state->mu);

    auto lit = state->lazy_bf16_weights.find(w_off);
    if (lit == state->lazy_bf16_weights.end() ||
        lit->second.clear_epoch != cur_epoch ||
        lit->second.K != K || lit->second.N != N ||
        lit->second.orig_type != tw->type) {
        const uint32_t K_pad = align_up_u32(K, 16u);
        const uint32_t N_pad = align_up_u32(N, 16u);
        const size_t raw_bytes = ggml_nbytes(tw);
        std::vector<uint8_t> raw_owned;
        const uint8_t* raw_ptr = nullptr;
        bool has_shadow = false;
        {
            std::lock_guard<std::mutex> lk(w_bctx->mu);
            has_shadow = (w_bctx->host_shadows.find(w_off) != w_bctx->host_shadows.end());
        }
        if (!has_shadow && mmap && w_off + raw_bytes <= w_bctx->ion.size()) {
            const uint8_t* sp = static_cast<const uint8_t*>(w_bctx->ion.map());
            if (sp) {
                w_bctx->ion.invalidate(static_cast<size_t>(w_off), raw_bytes);
                raw_ptr = sp + w_off;
            }
        }
        if (!raw_ptr) {
            raw_owned = fetch_tensor_bytes(tw);
            if (raw_owned.size() < raw_bytes) return false;
            raw_ptr = raw_owned.data();
        }

        const size_t payload_elems = static_cast<size_t>(N_pad) * K_pad;
        const size_t payload_bytes = payload_elems * sizeof(uint16_t);
        const size_t alloc_sz = align_up_sz(payload_bytes, 4096u);
        IonBuffer w_ion = rt->alloc_ion(alloc_sz);
        uint16_t* mapped_dst = mmap ? reinterpret_cast<uint16_t*>(w_ion.map()) : nullptr;
        std::vector<uint16_t> tmp_dst;
        uint16_t* dst_p = mapped_dst;
        if (!dst_p) {
            tmp_dst.assign(payload_elems, 0u);
            dst_p = tmp_dst.data();
        }
        const uint32_t k_tail = K_pad - K;
        auto pack_rows = [&](size_t n_b, size_t n_e) {
            for (size_t n = n_b; n < n_e; ++n) {
                uint16_t* dr = dst_p + n * K_pad;
                if (tw->type == GGML_TYPE_BF16) {
                    const uint16_t* sr = reinterpret_cast<const uint16_t*>(raw_ptr) + n * K;
                    std::memcpy(dr, sr, static_cast<size_t>(K) * sizeof(uint16_t));
                } else if (tw->type == GGML_TYPE_F16) {
                    const uint16_t* sr = reinterpret_cast<const uint16_t*>(raw_ptr) + n * K;
                    for (uint32_t k = 0; k < K; ++k) dr[k] = f32_to_bf16(f16_to_f32(sr[k]));
                } else {
                    const float* sr = reinterpret_cast<const float*>(raw_ptr) + n * K;
                    f32_to_bf16_vec(sr, dr, K);
                }
                if (k_tail > 0) std::memset(dr + K, 0, k_tail * sizeof(uint16_t));
            }
        };
        if (N >= 64u) {
            g_thread_pool().parallel_for(N, 32u, pack_rows, detail::WorkerPool::host_workers());
        } else {
            pack_rows(0u, N);
        }
        if (N_pad > N) {
            std::memset(dst_p + static_cast<size_t>(N) * K_pad, 0,
                        static_cast<size_t>(N_pad - N) * K_pad * sizeof(uint16_t));
        }
        if (mapped_dst) {
            w_ion.flush(0, payload_bytes);
        } else {
            w_ion.upload(tmp_dst.data(), payload_bytes, 0);
        }

        LazyBf16Weight entry;
        entry.ion = std::move(w_ion);
        entry.clear_epoch = cur_epoch;
        entry.K = K;
        entry.N = N;
        entry.K_pad = K_pad;
        entry.N_pad = N_pad;
        entry.orig_type = tw->type;
        lit = state->lazy_bf16_weights.insert_or_assign(w_off, std::move(entry)).first;
    }

    const auto& entry = lit->second;
    const uint32_t K_pad = entry.K_pad;
    const uint32_t N_pad = entry.N_pad;

    rt->sync_if_inflight();

    DirectTensorView xv, dv;
    const bool direct_x = tx->type == GGML_TYPE_F32 && ggml_is_contiguous(tx) &&
                          DirectTensorView::try_bind(tx, false, xv);
    const bool direct_d = node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                          DirectTensorView::try_bind(node, true, dv) &&
                          (!direct_x || !DirectTensorView::overlaps(xv, dv));
    std::vector<float> x_own, out_own;
    const float* xp = nullptr;
    if (direct_x) {
        xv.prepare_read();
        xp = reinterpret_cast<const float*>(xv.ptr);
    } else {
        x_own = fetch_tensor_as_f32_flat(tx);
        xp = x_own.data();
    }

    const size_t in_pad_elems = static_cast<size_t>(M_total) * K_pad;
    const size_t out_pad_elems = static_cast<size_t>(M_total) * N_pad;
    const size_t out_off = align_up_sz(in_pad_elems * sizeof(uint16_t), 256u);
    const size_t total_scratch = out_off + align_up_sz(out_pad_elems * sizeof(uint16_t), 256u);

    IonBuffer& scratch = state->ensure_scratch(*rt, total_scratch, mmap);
    if (K_pad == K) {
        upload_f32_as_bf16_slice(scratch, 0, xp, in_pad_elems, mmap);
    } else {
        std::vector<uint16_t> tmp_in(in_pad_elems, 0u);
        for (uint32_t m = 0; m < M_total; ++m) {
            f32_to_bf16_vec(xp + static_cast<size_t>(m) * K, tmp_in.data() + static_cast<size_t>(m) * K_pad, K);
        }
        upload_bf16_slice(scratch, 0, tmp_in.data(), in_pad_elems, mmap);
    }

    const auto& topo = rt->topology();
    const uint64_t topo_key = (static_cast<uint64_t>(topo.core_start) << 8) | topo.num_cores;
    uint64_t pk = mix_hash(0xA0D1BF03ULL, topo_key);
    pk = mix_hash(pk, (static_cast<uint64_t>(M_total) << 32) | K_pad);
    pk = mix_hash(pk, static_cast<uint64_t>(N_pad));

    auto& prog = state->get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
        Bf16MatMulConfig mm;
        mm.M = M_total;
        mm.K = K_pad;
        mm.N = N_pad;
        mm.tag_input = kTagIn;
        mm.offset_input = 0;
        mm.tag_output = kTagOut;
        mm.offset_output = 0;
        mm.tag_weight = kTagWeight;
        mm.offset_weight = 0;
        mm.emit_barriers = true;
        emit_bf16_matmul_4core(cmd, mm);
    });

    MultiFullnetRequest& req = state->req;
    req.reset_keep_capacity();
    req.inputs.push_back({scratch.device_addr(), make_tagged_addr(kTagIn, 0), 0});
    req.inputs.push_back({entry.ion.device_addr(), make_tagged_addr(kTagWeight, 0), 0});
    req.outputs.push_back({scratch.device_addr() + out_off, make_tagged_addr(kTagOut, 0), 0});
    prog.fill_request(req);
    rt->launch_async(req);
    rt->sync();

    float* out_p = nullptr;
    if (direct_d) {
        dv.prepare_write();
        out_p = reinterpret_cast<float*>(dv.ptr);
    } else {
        out_own.resize(static_cast<size_t>(M_total) * N);
        out_p = out_own.data();
    }

    if (N_pad == N) {
        download_bf16_as_f32_slice(scratch, out_off, out_p, static_cast<size_t>(M_total) * N, mmap);
    } else {
        const uint8_t* sp = (mmap && scratch.valid()) ? static_cast<const uint8_t*>(scratch.map()) : nullptr;
        if (sp) {
            scratch.invalidate(out_off, out_pad_elems * sizeof(uint16_t));
            const uint16_t* sb = reinterpret_cast<const uint16_t*>(sp + out_off);
            for (uint32_t m = 0; m < M_total; ++m) {
                bf16_to_f32_vec(sb + static_cast<size_t>(m) * N_pad, out_p + static_cast<size_t>(m) * N, N);
            }
        } else {
            std::vector<uint16_t> tmp_out(out_pad_elems);
            scratch.download(tmp_out.data(), out_pad_elems * sizeof(uint16_t), out_off);
            for (uint32_t m = 0; m < M_total; ++m) {
                bf16_to_f32_vec(tmp_out.data() + static_cast<size_t>(m) * N_pad, out_p + static_cast<size_t>(m) * N, N);
            }
        }
    }

    if (direct_d) dv.commit_write();
    else store_f32_to_tensor(node, out_own);
    return true;
}

// ============================================================================
// Phase 2A: Pure-Topology 1-Launch Audio Causal Decoder
//   Accelerates Qwen3-TTS Talker (28L) + CodePredictor (5L) [Prefill & Decode]
//   and IndexTTS-2.5 GPT-2 (24L, B=3 beam Decode & B=1 Prefill) in 1 launch/step.
// ============================================================================
namespace {

inline int32_t ac_op_i32(const ggml_tensor* t, int idx) noexcept {
    int32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + static_cast<size_t>(idx) * sizeof(int32_t),
                sizeof(int32_t));
    return v;
}

inline float ac_op_f32(const ggml_tensor* t, int idx) noexcept {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + static_cast<size_t>(idx) * sizeof(float),
                sizeof(float));
    return v;
}

const ggml_tensor* ac_strip_views(const ggml_tensor* t, bool strip_cont = false) noexcept {
    while (t) {
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            if (t->src[0]) {
                t = t->src[0];
                continue;
            }
            if (t->view_src) {
                t = t->view_src;
                continue;
            }
        }
        if (strip_cont && (t->op == GGML_OP_CONT || t->op == GGML_OP_CPY) && t->src[0]) {
            t = t->src[0];
            continue;
        }
        break;
    }
    return t;
}

const ggml_tensor* ac_strip_reshape_cont(const ggml_tensor* t) noexcept {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_CONT) && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

bool ac_is_leaf(const ggml_tensor* t) noexcept {
    return t && t->op == GGML_OP_NONE;
}

const ggml_tensor* ac_extract_1d_leaf(const ggml_tensor* t) noexcept {
    if (!t) return nullptr;
    const ggml_tensor* u = t;
    if (u->op == GGML_OP_REPEAT && u->src[0]) u = u->src[0];
    u = ac_strip_views(u, true);
    return ac_is_leaf(u) ? u : nullptr;
}

bool ac_match_unary(const ggml_tensor* n, ggml_unary_op uop, const ggml_tensor*& out_in) noexcept {
    if (!n) return false;
    n = ac_strip_reshape_cont(n);
    if (!n || n->op != GGML_OP_UNARY || !n->src[0]) return false;
    if (ggml_get_unary_op(n) != uop) return false;
    out_in = n->src[0];
    return true;
}

// Match RMSNorm or LayerNorm: [ADD(]MUL(RMS_NORM|NORM(x), w)[, b)]
bool ac_match_norm(const ggml_tensor* node, const ggml_tensor*& out_x,
                   const ggml_tensor*& out_w, const ggml_tensor*& out_b,
                   float& out_eps, bool& out_is_layernorm) noexcept {
    out_x = out_w = out_b = nullptr;
    out_eps = 1e-6f;
    out_is_layernorm = false;
    if (!node) return false;
    const ggml_tensor* cur = ac_strip_reshape_cont(node);
    if (cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        if (const ggml_tensor* b1 = ac_extract_1d_leaf(cur->src[1])) {
            out_b = b1;
            cur = ac_strip_reshape_cont(cur->src[0]);
        } else if (const ggml_tensor* b0 = ac_extract_1d_leaf(cur->src[0])) {
            out_b = b0;
            cur = ac_strip_reshape_cont(cur->src[1]);
        } else {
            return false;
        }
    }
    if (!cur || cur->op != GGML_OP_MUL || !cur->src[0] || !cur->src[1]) return false;
    const ggml_tensor* norm_n = nullptr;
    if (const ggml_tensor* w1 = ac_extract_1d_leaf(cur->src[1])) {
        out_w = w1;
        norm_n = ac_strip_reshape_cont(cur->src[0]);
    } else if (const ggml_tensor* w0 = ac_extract_1d_leaf(cur->src[0])) {
        out_w = w0;
        norm_n = ac_strip_reshape_cont(cur->src[1]);
    } else {
        return false;
    }
    if (!norm_n || !norm_n->src[0]) return false;
    if (norm_n->op == GGML_OP_RMS_NORM) {
        out_is_layernorm = false;
    } else if (norm_n->op == GGML_OP_NORM) {
        out_is_layernorm = true;
    } else {
        return false;
    }
    out_eps = ac_op_f32(norm_n, 0);
    out_x = ac_strip_reshape_cont(norm_n->src[0]);
    return out_x != nullptr;
}

bool ac_match_linear(const ggml_tensor* node, const ggml_tensor*& out_x,
                     const ggml_tensor*& out_w, const ggml_tensor*& out_b) noexcept {
    out_x = out_w = out_b = nullptr;
    if (!node) return false;
    const ggml_tensor* cur = ac_strip_reshape_cont(node);
    if (cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        const ggml_tensor* b1 = ac_extract_1d_leaf(cur->src[1]);
        const ggml_tensor* b0 = ac_extract_1d_leaf(cur->src[0]);
        if (b1 && ac_strip_reshape_cont(cur->src[0])->op == GGML_OP_MUL_MAT) {
            out_b = b1;
            cur = ac_strip_reshape_cont(cur->src[0]);
        } else if (b0 && ac_strip_reshape_cont(cur->src[1])->op == GGML_OP_MUL_MAT) {
            out_b = b0;
            cur = ac_strip_reshape_cont(cur->src[1]);
        } else {
            return false;
        }
    }
    if (!cur || cur->op != GGML_OP_MUL_MAT || !cur->src[0] || !cur->src[1]) return false;
    const ggml_tensor* w = ac_strip_reshape_cont(cur->src[0]);
    if (!ac_is_leaf(w) || w->ne[2] != 1 || w->ne[3] != 1) return false;
    out_w = w;
    out_x = ac_strip_reshape_cont(cur->src[1]);
    return out_x != nullptr;
}

struct MatchedAudioCausalLayer {
    const ggml_tensor* attn_norm_w = nullptr;
    const ggml_tensor* attn_norm_b = nullptr;
    float attn_norm_eps = 1e-6f;
    bool attn_is_ln = false;

    const ggml_tensor* qkv_w = nullptr;
    const ggml_tensor* qkv_b = nullptr;
    const ggml_tensor* q_w = nullptr;
    const ggml_tensor* q_b = nullptr;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* o_b = nullptr;

    const ggml_tensor* q_norm_w = nullptr;
    const ggml_tensor* k_norm_w = nullptr;
    float qk_norm_eps = 1e-6f;
    bool has_rope = false;
    RopeOpSpec rope;
    float attn_scale = 0.0f;

    // Static KV cache (decode mode via SET_ROWS)
    const ggml_tensor* cache_k = nullptr;
    const ggml_tensor* cache_v = nullptr;
    // Prefill K/V post-RoPE graph nodes (for exporting K/V outputs or CPY destinations)
    const ggml_tensor* k_post_node = nullptr;
    const ggml_tensor* v_post_node = nullptr;
    const ggml_tensor* k_export_dst = nullptr; // Either output tensor or CPY target view
    const ggml_tensor* v_export_dst = nullptr;
    const ggml_tensor* k_cpy_cache_base = nullptr; // Underlying cache_k if CPY into static cache view
    const ggml_tensor* v_cpy_cache_base = nullptr;

    const ggml_tensor* ffn_norm_w = nullptr;
    const ggml_tensor* ffn_norm_b = nullptr;
    float ffn_norm_eps = 1e-6f;
    bool ffn_is_ln = false;
    bool is_swiglu = true;
    bool gelu_erf = false;
    const ggml_tensor* gate_w = nullptr;
    const ggml_tensor* gate_b = nullptr;
    const ggml_tensor* up_w = nullptr;
    const ggml_tensor* up_b = nullptr;
    const ggml_tensor* down_w = nullptr;
    const ggml_tensor* down_b = nullptr;
    uint32_t ffn_size = 0;
};

struct MatchedAudioCausalGraph {
    const ggml_tensor* input_emb = nullptr;       // Direct [H_in, M, B] F32 input
    // Or token + pos embedding lookup: ADD(GET_ROWS(tok_emb, tok_ids), GET_ROWS(pos_emb, pos_ids))
    const ggml_tensor* tok_emb_w = nullptr;
    const ggml_tensor* tok_ids = nullptr;
    const ggml_tensor* pos_emb_w = nullptr;
    const ggml_tensor* pos_ids = nullptr;
    // Optional input projection (e.g. CodePredictor small_to_mtp_projection 2048->1024)
    const ggml_tensor* inp_proj_w = nullptr;
    const ggml_tensor* inp_proj_b = nullptr;

    const ggml_tensor* rope_positions = nullptr;
    const ggml_tensor* cache_slots = nullptr;
    const ggml_tensor* attention_mask = nullptr;

    std::vector<MatchedAudioCausalLayer> layers;

    const ggml_tensor* final_norm_w = nullptr;
    const ggml_tensor* final_norm_b = nullptr;
    float final_norm_eps = 1e-6f;
    bool final_is_ln = false;
    // Optional second final LayerNorm (IndexTTS-2.5 gpt.ln_f -> final_norm)
    const ggml_tensor* final2_norm_w = nullptr;
    const ggml_tensor* final2_norm_b = nullptr;
    float final2_norm_eps = 1e-5f;
    bool final2_is_ln = false;

    const ggml_tensor* lm_head_w = nullptr;
    const ggml_tensor* lm_head_b = nullptr;

    const ggml_tensor* logits_out = nullptr;
    const ggml_tensor* hidden_out = nullptr; // Optional second output (last_hidden)
    bool slice_last_step = false;            // True if logits/hidden sliced to step M-1

    bool is_static_cache = false;            // True if layers use SET_ROWS on persistent cache_k/v
    uint32_t B = 1;
    uint32_t M_seq = 1;                      // Sequence length per batch item
    uint32_t H = 0;
    uint32_t H_in = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab = 0;
    uint32_t cache_steps = 0;
    uint64_t slab_hash = 0;
};

bool match_audio_causal_decoder_graph(const ggml_cgraph* cgraph, MatchedAudioCausalGraph& out,
                                      bool /*debug_log*/ = false) {
    out = MatchedAudioCausalGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 40) return false;

    // 1. Locate logits anchor: scan backward from n_nodes-1 for last Linear whose input is Norm (or Slice of Norm)
    const ggml_tensor* logits_node = nullptr;
    const ggml_tensor* lm_in = nullptr;
    const ggml_tensor* lm_w = nullptr;
    const ggml_tensor* lm_b = nullptr;

    for (int i = n_nodes - 1; i >= std::max(0, n_nodes - 160); --i) {
        const ggml_tensor* n = ggml_graph_node(cg, i);
        if (!n) continue;
        if (n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_ADD && n->op != GGML_OP_RESHAPE) continue;
        const ggml_tensor* cand_in = nullptr;
        const ggml_tensor* cand_w = nullptr;
        const ggml_tensor* cand_b = nullptr;
        if (!ac_match_linear(n, cand_in, cand_w, cand_b)) continue;
        // Must have GGML_TENSOR_FLAG_OUTPUT or be the very last node
        const bool is_out = (i == n_nodes - 1) || ((n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
        if (!is_out) continue;
        // Check if cand_in (unwrapping optional Slice/View/Cont) is RMS_NORM or NORM
        const ggml_tensor* probe = ac_strip_views(cand_in, true);
        const ggml_tensor* nx = nullptr;
        const ggml_tensor* nw = nullptr;
        const ggml_tensor* nb = nullptr;
        float neps = 0.0f;
        bool nis_ln = false;
        if (ac_match_norm(probe, nx, nw, nb, neps, nis_ln)) {
            logits_node = n;
            lm_in = cand_in;
            lm_w = cand_w;
            lm_b = cand_b;
            break;
        }
    }
    if (!logits_node || !lm_w || !lm_in) {
        return false;
    }

    out.logits_out = logits_node;
    out.lm_head_w = lm_w;
    out.lm_head_b = lm_b;
    out.vocab = static_cast<uint32_t>(lm_w->ne[1]);
    out.H = static_cast<uint32_t>(lm_w->ne[0]);
    if (out.H < 128u || (out.H % 16u) != 0 || out.vocab == 0) return false;

    // Check if lm_in (or a view on lm_in's chain) is marked as hidden_out
    const ggml_tensor* cur = lm_in;
    auto check_hidden_out = [&](const ggml_tensor* t) {
        if (t && (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 &&
            t->ne[0] == static_cast<int64_t>(out.H)) {
            out.hidden_out = t;
        }
    };
    check_hidden_out(cur);
    // Unwrap optional final slice (LastStep mode: VIEW with view_offs > 0 or ne[1] == 1)
    {
        const ggml_tensor* u = cur;
        while (u && (u->op == GGML_OP_RESHAPE || u->op == GGML_OP_CONT || u->op == GGML_OP_VIEW)) {
            check_hidden_out(u);
            if (u->op == GGML_OP_VIEW) {
                const ggml_tensor* src = u->src[0] ? u->src[0] : u->view_src;
                if (src && u->ne[1] == 1 && src->ne[1] > 1) {
                    out.slice_last_step = true;
                }
                u = src;
            } else {
                u = u->src[0];
            }
        }
        cur = u;
        check_hidden_out(cur);
    }

    // Match Final Norm (and optional double Final LayerNorm for IndexTTS-2.5)
    const ggml_tensor* norm_x = nullptr;
    if (!ac_match_norm(cur, norm_x, out.final_norm_w, out.final_norm_b, out.final_norm_eps, out.final_is_ln)) {
        return false;
    }
    check_hidden_out(norm_x);
    {
        const ggml_tensor* prev_x = nullptr;
        const ggml_tensor* prev_w = nullptr;
        const ggml_tensor* prev_b = nullptr;
        float prev_eps = 0.0f;
        bool prev_is_ln = false;
        if (ac_match_norm(norm_x, prev_x, prev_w, prev_b, prev_eps, prev_is_ln)) {
            // Double final norm: first applied is prev (final_norm), second applied is cur (final2_norm)
            out.final2_norm_w = out.final_norm_w;
            out.final2_norm_b = out.final_norm_b;
            out.final2_norm_eps = out.final_norm_eps;
            out.final2_is_ln = out.final_is_ln;
            out.final_norm_w = prev_w;
            out.final_norm_b = prev_b;
            out.final_norm_eps = prev_eps;
            out.final_is_ln = prev_is_ln;
            norm_x = prev_x;
        }
    }

    // Also scan nodes near logits_node for any hidden_output view of cur/norm_x
    if (!out.hidden_out) {
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor* n = ggml_graph_node(cg, i);
            if (!n || n == logits_node) continue;
            if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) continue;
            if (n->ne[0] != static_cast<int64_t>(out.H)) continue;
            if (ac_strip_views(n, true) == ac_strip_views(cur, true)) {
                out.hidden_out = n;
                break;
            }
        }
    }

    // Determine B and M_seq from norm_x ([H, M_seq, B] in GGML)
    if (!norm_x || norm_x->ne[0] != static_cast<int64_t>(out.H)) return false;
    out.M_seq = static_cast<uint32_t>(std::max<int64_t>(1, norm_x->ne[1]));
    out.B = static_cast<uint32_t>(std::max<int64_t>(1, norm_x->ne[2]));
    if (out.B > GqaAttentionConfig::kMaxTagStreams) return false;
    if (out.M_seq > 1 && out.B > 1) return false;

    // 2. Walk transformer decoder layers backward
    std::vector<MatchedAudioCausalLayer> rev_layers;
    rev_layers.reserve(32u);

    auto match_one_layer = [&](const ggml_tensor* layer_out, const ggml_tensor*& out_prev_x,
                               MatchedAudioCausalLayer& ly) -> bool {
        const ggml_tensor* add2 = ac_strip_reshape_cont(layer_out);
        if (!add2 || add2->op != GGML_OP_ADD || !add2->src[0] || !add2->src[1]) return false;

        auto match_ffn = [&](const ggml_tensor* br, const ggml_tensor* exp_in) -> bool {
            const ggml_tensor* mid = nullptr;
            if (!ac_match_linear(br, mid, ly.down_w, ly.down_b)) return false;
            mid = ac_strip_reshape_cont(mid);
            const ggml_tensor* ffn_ln_out = nullptr;
            if (mid->op == GGML_OP_GLU && mid->src[0] && mid->src[1]) {
                // Fused split SwiGLU: ggml_swiglu_split(gate_lin, up_lin)
                ly.is_swiglu = true;
                const ggml_tensor* gx = nullptr;
                const ggml_tensor* ux = nullptr;
                if (!ac_match_linear(mid->src[0], gx, ly.gate_w, ly.gate_b)) return false;
                if (!ac_match_linear(mid->src[1], ux, ly.up_w, ly.up_b)) return false;
                if (ac_strip_reshape_cont(gx) != ac_strip_reshape_cont(ux)) return false;
                ffn_ln_out = gx;
                ly.ffn_size = static_cast<uint32_t>(ly.gate_w->ne[1]);
            } else if (mid->op == GGML_OP_MUL && mid->src[0] && mid->src[1]) {
                // SwiGLU: MUL(SILU(Linear(gate)), Linear(up))
                ly.is_swiglu = true;
                const ggml_tensor* gate_lin = nullptr;
                const ggml_tensor* up_lin = nullptr;
                if (ac_match_unary(mid->src[0], GGML_UNARY_OP_SILU, gate_lin)) {
                    up_lin = mid->src[1];
                } else if (ac_match_unary(mid->src[1], GGML_UNARY_OP_SILU, gate_lin)) {
                    up_lin = mid->src[0];
                } else {
                    return false;
                }
                const ggml_tensor* gx = nullptr;
                const ggml_tensor* ux = nullptr;
                if (!ac_match_linear(gate_lin, gx, ly.gate_w, ly.gate_b)) return false;
                if (!ac_match_linear(up_lin, ux, ly.up_w, ly.up_b)) return false;
                if (ac_strip_reshape_cont(gx) != ac_strip_reshape_cont(ux)) return false;
                ffn_ln_out = gx;
                ly.ffn_size = static_cast<uint32_t>(ly.gate_w->ne[1]);
            } else {
                // Standard 2-linear GELU FFN: GELU/GELU_ERF(Linear(fc1))
                ly.is_swiglu = false;
                const ggml_tensor* fc1_out = nullptr;
                if (ac_match_unary(mid, GGML_UNARY_OP_GELU, fc1_out)) {
                    ly.gelu_erf = false;
                } else if (ac_match_unary(mid, GGML_UNARY_OP_GELU_ERF, fc1_out)) {
                    ly.gelu_erf = true;
                } else {
                    return false;
                }
                if (!ac_match_linear(fc1_out, ffn_ln_out, ly.up_w, ly.up_b)) return false;
                ly.ffn_size = static_cast<uint32_t>(ly.up_w->ne[1]);
            }
            if (ly.ffn_size == 0 || (ly.ffn_size % 16u) != 0) return false;
            const ggml_tensor* x_in = nullptr;
            if (!ac_match_norm(ffn_ln_out, x_in, ly.ffn_norm_w, ly.ffn_norm_b,
                               ly.ffn_norm_eps, ly.ffn_is_ln)) {
                return false;
            }
            return ac_strip_reshape_cont(x_in) == ac_strip_reshape_cont(exp_in);
        };

        const ggml_tensor* post_attn = nullptr;
        if (match_ffn(add2->src[1], add2->src[0])) {
            post_attn = add2->src[0];
        } else if (match_ffn(add2->src[0], add2->src[1])) {
            post_attn = add2->src[1];
        } else {
            return false;
        }

        // Attention residual ADD(layer_in, attn_branch)
        const ggml_tensor* add1 = ac_strip_reshape_cont(post_attn);
        if (!add1 || add1->op != GGML_OP_ADD || !add1->src[0] || !add1->src[1]) return false;

        auto match_attn = [&](const ggml_tensor* br, const ggml_tensor* exp_in) -> bool {
            const ggml_tensor* ctx_in = nullptr;
            if (!ac_match_linear(br, ctx_in, ly.o_w, ly.o_b)) return false;
            const ggml_tensor* ctx_n = ac_strip_views(ctx_in, true);
            if (!ctx_n) return false;

            const ggml_tensor* q_src = nullptr;
            const ggml_tensor* k_src = nullptr;
            const ggml_tensor* v_src = nullptr;
            const ggml_tensor* mask_src = nullptr;
            uint32_t n_heads = 0;
            uint32_t n_kv_heads = 0;
            uint32_t head_dim = 0;

            if (ctx_n->op == GGML_OP_FLASH_ATTN_EXT && ctx_n->src[0] && ctx_n->src[1] && ctx_n->src[2]) {
                q_src = ctx_n->src[0];
                k_src = ctx_n->src[1];
                v_src = ctx_n->src[2];
                mask_src = ctx_n->src[3];
                ly.attn_scale = ac_op_f32(ctx_n, 0);
                head_dim = static_cast<uint32_t>(q_src->ne[0]);
                n_heads = static_cast<uint32_t>(q_src->ne[2]);
                n_kv_heads = static_cast<uint32_t>(k_src->ne[2]);
            } else if (ctx_n->op == GGML_OP_MUL_MAT && ctx_n->src[0] && ctx_n->src[1]) {
                // Manual prefill causal attention: MUL_MAT(v_rep, SOFT_MAX([DIAG_MASK_INF(SCALE(]MUL_MAT(k_rep, q)[))]))
                const ggml_tensor* sm = ac_strip_views(ctx_n->src[1], true);
                const ggml_tensor* v_cand = ctx_n->src[0];
                if (!sm || sm->op != GGML_OP_SOFT_MAX) {
                    sm = ac_strip_views(ctx_n->src[0], true);
                    v_cand = ctx_n->src[1];
                }
                if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
                ly.attn_scale = ac_op_f32(sm, 0);
                mask_src = sm->src[1];
                v_src = v_cand;

                const ggml_tensor* sc = ac_strip_views(sm->src[0], true);
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
                if (sc && sc->op == GGML_OP_DIAG_MASK_INF && sc->src[0]) {
                    sc = ac_strip_views(sc->src[0], true);
                }
#endif
                if (sc && sc->op == GGML_OP_SCALE && sc->src[0]) {
                    const float sf = ac_op_f32(sc, 0);
                    if (sf > 0.0f) ly.attn_scale = sf;
                    sc = ac_strip_views(sc->src[0], true);
                }
                if (!sc || sc->op != GGML_OP_MUL_MAT || !sc->src[0] || !sc->src[1]) return false;
                k_src = sc->src[0];
                q_src = sc->src[1];
                head_dim = static_cast<uint32_t>(q_src->ne[0]);
                n_heads = static_cast<uint32_t>(q_src->ne[2]);

                // Unwrap repeat_kv_heads if GQA repeated K/V via GGML_OP_REPEAT
                auto unwrap_repeat_kv = [](const ggml_tensor* t) -> const ggml_tensor* {
                    const ggml_tensor* u = ac_strip_views(t, true);
                    if (u && u->op == GGML_OP_REPEAT && u->src[0]) {
                        return ac_strip_views(u->src[0], true);
                    }
                    return u;
                };
                k_src = unwrap_repeat_kv(k_src);
                v_src = unwrap_repeat_kv(v_src);
                n_kv_heads = static_cast<uint32_t>(k_src->ne[1]);
                // Check k_src shape: either [D, n_kv_heads, S, B] or [D, S, n_kv_heads, B]
                if (k_src->ne[1] == static_cast<int64_t>(out.M_seq) &&
                    k_src->ne[2] != static_cast<int64_t>(out.M_seq)) {
                    n_kv_heads = static_cast<uint32_t>(k_src->ne[2]);
                }
            } else {
                return false;
            }

            if (head_dim == 0 || (head_dim % 32u) != 0 || n_heads == 0 || n_kv_heads == 0 ||
                (n_heads % n_kv_heads) != 0) {
                return false;
            }
            if (out.n_heads == 0) {
                out.n_heads = n_heads;
                out.n_kv_heads = n_kv_heads;
                out.head_dim = head_dim;
            } else if (out.n_heads != n_heads || out.n_kv_heads != n_kv_heads || out.head_dim != head_dim) {
                return false;
            }

            if (mask_src) {
                if (!out.attention_mask) out.attention_mask = mask_src;
                else if (out.attention_mask != mask_src) return false;
            }

            // Check if k_src / v_src come from GGML_OP_SET_ROWS (static KV cache decode)
            const ggml_tensor* k_cur = ac_strip_views(k_src, true);
            const ggml_tensor* v_cur = ac_strip_views(v_src, true);
            if (k_cur && k_cur->op == GGML_OP_SET_ROWS && k_cur->src[0] && k_cur->src[1] && k_cur->src[2] &&
                v_cur && v_cur->op == GGML_OP_SET_ROWS && v_cur->src[0] && v_cur->src[1] && v_cur->src[2]) {
                out.is_static_cache = true;
                ly.cache_k = ac_strip_views(k_cur->src[2], false);
                ly.cache_v = ac_strip_views(v_cur->src[2], false);
                const ggml_tensor* slots = k_cur->src[1];
                if (!out.cache_slots) out.cache_slots = slots;
                else if (out.cache_slots != slots) return false;
                if (!ly.cache_k || !ly.cache_v || !ac_is_leaf(ly.cache_k) || !ac_is_leaf(ly.cache_v)) {
                    return false;
                }
                const uint32_t cs = static_cast<uint32_t>(ly.cache_k->ne[2]);
                if (out.cache_steps == 0) out.cache_steps = cs;
                else if (out.cache_steps != cs) return false;
                k_cur = ac_strip_views(k_cur->src[0], true);
                v_cur = ac_strip_views(v_cur->src[0], true);
            } else {
                if (out.is_static_cache) return false;
            }

            // Save post-RoPE k/v nodes for prefill export matching
            ly.k_post_node = k_cur;
            ly.v_post_node = v_cur;

            // Optional RoPE on Q and K
            const ggml_tensor* q_cur = ac_strip_views(q_src, true);
            if (q_cur && q_cur->op == GGML_OP_ROPE && q_cur->src[0] && q_cur->src[1] &&
                k_cur && k_cur->op == GGML_OP_ROPE && k_cur->src[0] && k_cur->src[1]) {
                ly.has_rope = true;
                ly.rope.n_dims = ac_op_i32(q_cur, 1);
                ly.rope.mode = ac_op_i32(q_cur, 2);
                ly.rope.no_trunc = ac_op_i32(q_cur, 3);
                ly.rope.n_ctx_orig = ac_op_i32(q_cur, 4);
                ly.rope.freq_base = ac_op_f32(q_cur, 5);
                ly.rope.freq_scale = ac_op_f32(q_cur, 6);
                ly.rope.ext_factor = ac_op_f32(q_cur, 7);
                ly.rope.attn_factor = ac_op_f32(q_cur, 8);
                ly.rope.beta_fast = ac_op_f32(q_cur, 9);
                ly.rope.beta_slow = ac_op_f32(q_cur, 10);
                for (int si = 0; si < 4; ++si) ly.rope.sections[si] = ac_op_i32(q_cur, 11 + si);
                ly.rope.pos = q_cur->src[1];
                ly.rope.freq_factors = q_cur->src[2];
                if (!out.rope_positions) out.rope_positions = q_cur->src[1];
                else if (out.rope_positions != q_cur->src[1]) return false;
                q_cur = ac_strip_views(q_cur->src[0], true);
                k_cur = ac_strip_views(k_cur->src[0], true);
            }

            // Optional per-head QK-RMSNorm
            {
                const ggml_tensor* qnx = nullptr;
                const ggml_tensor* qnw = nullptr;
                const ggml_tensor* qnb = nullptr;
                float qneps = 1e-6f;
                bool qnis_ln = false;
                if (ac_match_norm(q_cur, qnx, qnw, qnb, qneps, qnis_ln) && !qnis_ln && !qnb) {
                    const ggml_tensor* knx = nullptr;
                    const ggml_tensor* knw = nullptr;
                    const ggml_tensor* knb = nullptr;
                    float kneps = 1e-6f;
                    bool knis_ln = false;
                    if (!ac_match_norm(k_cur, knx, knw, knb, kneps, knis_ln) || knis_ln || knb) {
                        return false;
                    }
                    ly.q_norm_w = qnw;
                    ly.k_norm_w = knw;
                    ly.qk_norm_eps = qneps;
                    q_cur = ac_strip_views(qnx, true);
                    k_cur = ac_strip_views(knx, true);
                }
            }

            // Trace Q, K, V back to either fused QKV Linear or 3 separate Linears
            const ggml_tensor* q_lin = ac_strip_views(q_cur, true);
            const ggml_tensor* k_lin = ac_strip_views(k_cur, true);
            const ggml_tensor* v_lin = ac_strip_views(v_cur, true);
            const ggml_tensor* attn_ln_out = nullptr;
            if (q_lin == k_lin && q_lin == v_lin) {
                if (!ac_match_linear(q_lin, attn_ln_out, ly.qkv_w, ly.qkv_b)) return false;
            } else {
                const ggml_tensor* kx = nullptr;
                const ggml_tensor* vx = nullptr;
                if (!ac_match_linear(q_lin, attn_ln_out, ly.q_w, ly.q_b)) return false;
                if (!ac_match_linear(k_lin, kx, ly.k_w, ly.k_b)) return false;
                if (!ac_match_linear(v_lin, vx, ly.v_w, ly.v_b)) return false;
                if (ac_strip_reshape_cont(kx) != ac_strip_reshape_cont(attn_ln_out) ||
                    ac_strip_reshape_cont(vx) != ac_strip_reshape_cont(attn_ln_out)) {
                    return false;
                }
            }

            const ggml_tensor* x_in = nullptr;
            if (!ac_match_norm(attn_ln_out, x_in, ly.attn_norm_w, ly.attn_norm_b,
                               ly.attn_norm_eps, ly.attn_is_ln)) {
                return false;
            }
            return ac_strip_reshape_cont(x_in) == ac_strip_reshape_cont(exp_in);
        };

        if (match_attn(add1->src[1], add1->src[0])) {
            out_prev_x = add1->src[0];
            return true;
        }
        if (match_attn(add1->src[0], add1->src[1])) {
            out_prev_x = add1->src[1];
            return true;
        }
        return false;
    };

    const ggml_tensor* cursor = norm_x;
    while (cursor) {
        MatchedAudioCausalLayer ly;
        const ggml_tensor* prev_x = nullptr;
        if (!match_one_layer(cursor, prev_x, ly)) {
            break;
        }
        rev_layers.push_back(ly);
        cursor = prev_x;
    }
    if (rev_layers.size() < 2u) return false;
    out.layers.assign(rev_layers.rbegin(), rev_layers.rend());

    // 3. Match input stem: optional input_proj Linear, then leaf input OR GET_ROWS(tok)+GET_ROWS(pos)
    cursor = ac_strip_reshape_cont(cursor);
    if (!ac_is_leaf(cursor)) {
        const ggml_tensor* px = nullptr;
        const ggml_tensor* pw = nullptr;
        const ggml_tensor* pb = nullptr;
        if (ac_match_linear(cursor, px, pw, pb)) {
            out.inp_proj_w = pw;
            out.inp_proj_b = pb;
            cursor = ac_strip_reshape_cont(px);
        }
    }
    if (ac_is_leaf(cursor) && cursor->type == GGML_TYPE_F32) {
        out.input_emb = cursor;
        out.H_in = static_cast<uint32_t>(cursor->ne[0]);
    } else if (cursor && cursor->op == GGML_OP_ADD && cursor->src[0] && cursor->src[1]) {
        const ggml_tensor* g0 = ac_strip_views(cursor->src[0], true);
        const ggml_tensor* g1 = ac_strip_views(cursor->src[1], true);
        if (g0 && g0->op == GGML_OP_GET_ROWS && g0->src[0] && g0->src[1] &&
            g1 && g1->op == GGML_OP_GET_ROWS && g1->src[0] && g1->src[1]) {
            const ggml_tensor* w0 = ac_strip_views(g0->src[0], true);
            const ggml_tensor* i0 = ac_strip_views(g0->src[1], true);
            const ggml_tensor* w1 = ac_strip_views(g1->src[0], true);
            const ggml_tensor* i1 = ac_strip_views(g1->src[1], true);
            if (ac_is_leaf(w0) && ac_is_leaf(i0) && ac_is_leaf(w1) && ac_is_leaf(i1)) {
                out.tok_emb_w = w0;
                out.tok_ids = i0;
                out.pos_emb_w = w1;
                out.pos_ids = i1;
                out.H_in = out.H;
            } else {
                return false;
            }
        } else {
            return false;
        }
    } else {
        return false;
    }

    // 4. For Prefill (!is_static_cache): match any KV export nodes (CPY into static cache or OUTPUT CONT)
    if (!out.is_static_cache) {
        std::unordered_map<const ggml_tensor*, std::pair<size_t, bool>> kv_map;
        for (size_t il = 0; il < out.layers.size(); ++il) {
            kv_map[out.layers[il].k_post_node] = {il, true};
            kv_map[out.layers[il].v_post_node] = {il, false};
        }
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor* n = ggml_graph_node(cg, i);
            if (!n) continue;
            if (n->op == GGML_OP_CPY && n->src[0] && n->src[1]) {
                const ggml_tensor* src_base = ac_strip_views(n->src[0], true);
                auto it = kv_map.find(src_base);
                if (it != kv_map.end()) {
                    auto& ly = out.layers[it->second.first];
                    const ggml_tensor* dst_base = ac_strip_views(n->src[1], false);
                    if (it->second.second) {
                        ly.k_export_dst = n->src[1];
                        ly.k_cpy_cache_base = dst_base;
                    } else {
                        ly.v_export_dst = n->src[1];
                        ly.v_cpy_cache_base = dst_base;
                    }
                }
            } else if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                const ggml_tensor* base = ac_strip_views(n, true);
                auto it = kv_map.find(base);
                if (it != kv_map.end()) {
                    auto& ly = out.layers[it->second.first];
                    if (it->second.second) ly.k_export_dst = n;
                    else ly.v_export_dst = n;
                }
            }
        }
    }

    // 5. Compute structural weight slab hash
    uint64_t h = 0x4155444341555331ULL;
    h = mix_hash(h, (static_cast<uint64_t>(out.layers.size()) << 32) | out.H);
    h = mix_hash(h, (static_cast<uint64_t>(out.n_heads) << 32) | (static_cast<uint64_t>(out.n_kv_heads) << 16) | out.head_dim);
    h = mix_hash(h, (static_cast<uint64_t>(out.vocab) << 32) | out.H_in);
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.lm_head_w->data));
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.layers.front().o_w->data));
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.layers.back().o_w->data));
    if (out.inp_proj_w) h = mix_hash(h, reinterpret_cast<uintptr_t>(out.inp_proj_w->data));
    out.slab_hash = h;
    return true;
}

// Helper: copy [steps, n_kv_heads, head_dim] from GGML cache tensor (shape [D, n_kv_heads, cache_steps, B])
// into head-major BF16 kv_shadow [B, 2, n_kv_heads, max_seq, D] for stream `s` and layer `il`.
void upload_ggml_kv_prefix_to_shadow(const ggml_tensor* ggml_cache, bool is_v,
                                     AudioCausalKvShadow& sh, uint32_t il, uint32_t s,
                                     uint32_t steps, bool mmap) {
    if (steps == 0) return;
    const uint32_t n_kvh = sh.n_kv_heads;
    const uint32_t D = sh.head_dim;
    const uint32_t cache_steps = static_cast<uint32_t>(ggml_cache->ne[2]);
    const size_t row_elems = static_cast<size_t>(n_kvh) * D;
    const size_t elem_size = (ggml_cache->type == GGML_TYPE_F32) ? 4u : 2u;
    const size_t batch_byte_off = static_cast<size_t>(s) * cache_steps * row_elems * elem_size;
    const size_t copy_bytes = static_cast<size_t>(steps) * row_elems * elem_size;

    std::vector<uint8_t> raw(copy_bytes);
    if (ggml_cache->buffer && !ggml_backend_buffer_is_host(ggml_cache->buffer)) {
        BufferContext* bctx = find_buffer(ggml_cache->buffer);
        if (bctx) {
            bctx->read_raw(bctx->offset_of(ggml_cache) + batch_byte_off, raw.data(), copy_bytes);
        } else {
            return;
        }
    } else if (ggml_cache->data) {
        std::memcpy(raw.data(), reinterpret_cast<const uint8_t*>(ggml_cache->data) + batch_byte_off, copy_bytes);
    } else {
        return;
    }

    const uint64_t kv_base = static_cast<uint64_t>(il) * sh.layer_stride +
                             static_cast<uint64_t>(s) * sh.stream_stride +
                             (is_v ? sh.half_kv_bytes : 0ULL);
    uint8_t* mapped = (mmap && sh.kv_ion.valid()) ? static_cast<uint8_t*>(sh.kv_ion.map()) : nullptr;
    std::vector<uint16_t> head_buf(static_cast<size_t>(steps) * D);

    for (uint32_t h = 0; h < n_kvh; ++h) {
        for (uint32_t t = 0; t < steps; ++t) {
            uint16_t* dst = head_buf.data() + static_cast<size_t>(t) * D;
            const size_t src_idx = (static_cast<size_t>(t) * n_kvh + h) * D;
            if (ggml_cache->type == GGML_TYPE_F32) {
                f32_to_bf16_vec(reinterpret_cast<const float*>(raw.data()) + src_idx, dst, D);
            } else if (ggml_cache->type == GGML_TYPE_F16) {
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(raw.data()) + src_idx;
                for (uint32_t d = 0; d < D; ++d) dst[d] = f32_to_bf16(f16_to_f32(sp[d]));
            } else {
                std::memcpy(dst, reinterpret_cast<const uint16_t*>(raw.data()) + src_idx, D * sizeof(uint16_t));
            }
        }
        const uint64_t dst_off = kv_base + static_cast<uint64_t>(h) * sh.max_seq * D * 2ULL;
        const size_t bytes = head_buf.size() * sizeof(uint16_t);
        if (mapped) {
            std::memcpy(mapped + dst_off, head_buf.data(), bytes);
            sh.kv_ion.flush(static_cast<size_t>(dst_off), bytes);
        } else {
            sh.kv_ion.upload(head_buf.data(), bytes, static_cast<size_t>(dst_off));
        }
    }
}

// Helper: write back `n_rows` newly computed KV rows starting at `row_start` from kv_shadow -> GGML tensor
void writeback_shadow_kv_to_ggml(const ggml_tensor* ggml_dst, bool is_v,
                                 AudioCausalKvShadow& sh, uint32_t il, uint32_t s,
                                 uint32_t src_row_start, uint32_t dst_row_start,
                                 uint32_t n_rows, bool dst_is_head_major, bool mmap) {
    if (!ggml_dst || n_rows == 0) return;
    const uint32_t n_kvh = sh.n_kv_heads;
    const uint32_t D = sh.head_dim;
    const uint64_t kv_base = static_cast<uint64_t>(il) * sh.layer_stride +
                             static_cast<uint64_t>(s) * sh.stream_stride +
                             (is_v ? sh.half_kv_bytes : 0ULL);
    const uint8_t* mapped = (mmap && sh.kv_ion.valid()) ? static_cast<const uint8_t*>(sh.kv_ion.map()) : nullptr;

    std::vector<uint16_t> bf_tmp(static_cast<size_t>(n_rows) * D);
    std::vector<float> f32_buf(static_cast<size_t>(n_rows) * n_kvh * D);
    for (uint32_t h = 0; h < n_kvh; ++h) {
        const uint64_t src_off = kv_base + (static_cast<uint64_t>(h) * sh.max_seq + src_row_start) * D * 2ULL;
        const size_t bytes = static_cast<size_t>(n_rows) * D * 2u;
        const uint16_t* sp = nullptr;
        if (mapped) {
            sh.kv_ion.invalidate(static_cast<size_t>(src_off), bytes);
            sp = reinterpret_cast<const uint16_t*>(mapped + src_off);
        } else {
            sh.kv_ion.download(bf_tmp.data(), bytes, static_cast<size_t>(src_off));
            sp = bf_tmp.data();
        }
        for (uint32_t r = 0; r < n_rows; ++r) {
            float* out_p = dst_is_head_major
                               ? (f32_buf.data() + (static_cast<size_t>(h) * n_rows + r) * D)
                               : (f32_buf.data() + (static_cast<size_t>(r) * n_kvh + h) * D);
            bf16_to_f32_vec(sp + static_cast<size_t>(r) * D, out_p, D);
        }
    }

    if (dst_is_head_major) {
        store_f32_to_tensor(ggml_dst, f32_buf);
        return;
    }

    // Write contiguous [n_rows, n_kvh, D] into ggml_dst at batch `s`, row `dst_row_start`
    const uint32_t cache_steps = (ggml_dst->ne[2] > 1) ? static_cast<uint32_t>(ggml_dst->ne[2]) : n_rows;
    const size_t row_elems = static_cast<size_t>(n_kvh) * D;
    const size_t elem_size = (ggml_dst->type == GGML_TYPE_F32) ? 4u : 2u;
    const size_t byte_off = (static_cast<size_t>(s) * cache_steps + dst_row_start) * row_elems * elem_size;

    std::vector<uint8_t> out_raw(f32_buf.size() * elem_size);
    if (ggml_dst->type == GGML_TYPE_F32) {
        std::memcpy(out_raw.data(), f32_buf.data(), out_raw.size());
    } else if (ggml_dst->type == GGML_TYPE_F16) {
        auto* p16 = reinterpret_cast<uint16_t*>(out_raw.data());
        for (size_t i = 0; i < f32_buf.size(); ++i) p16[i] = f32_to_f16(f32_buf[i]);
    } else {
        f32_to_bf16_vec(f32_buf.data(), reinterpret_cast<uint16_t*>(out_raw.data()), f32_buf.size());
    }

    if (ggml_dst->buffer && !ggml_backend_buffer_is_host(ggml_dst->buffer)) {
        BufferContext* bctx = find_buffer(ggml_dst->buffer);
        if (bctx) {
            bctx->write_raw(bctx->offset_of(ggml_dst) + byte_off, out_raw.data(), out_raw.size());
        }
    } else if (ggml_dst->data) {
        std::memcpy(reinterpret_cast<uint8_t*>(ggml_dst->data) + byte_off, out_raw.data(), out_raw.size());
    }
}

bool try_execute_audio_causal_decoder(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    MatchedAudioCausalGraph g;
    if (!match_audio_causal_decoder_graph(cgraph, g, ctx.debug)) {
        return false;
    }

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;

    ggml_backend_buffer_t w_ggml_buf = g.layers[0].o_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return false;

    auto check_w = [&](const ggml_tensor* t) { return !t || t->buffer == w_ggml_buf; };
    if (!check_w(g.lm_head_w) || !check_w(g.inp_proj_w)) return false;
    for (const auto& ly : g.layers) {
        if (!check_w(ly.qkv_w) || !check_w(ly.q_w) || !check_w(ly.k_w) || !check_w(ly.v_w) ||
            !check_w(ly.o_w) || !check_w(ly.gate_w) || !check_w(ly.up_w) || !check_w(ly.down_w)) {
            return false;
        }
    }

    const uint32_t B = g.B;
    const uint32_t M_seq = g.M_seq;
    const uint32_t M_total = B * M_seq;
    const uint32_t H = g.H;
    const uint32_t D = g.head_dim;
    const uint32_t n_heads = g.n_heads;
    const uint32_t n_kv_heads = g.n_kv_heads;
    const uint32_t q_dim = n_heads * D;
    const uint32_t kv_dim = n_kv_heads * D;
    // Check if lm_head_w is already in-place DQ2-repacked in wbuf (supports arbitrary N directly without re-repacking!)
    bool lm_head_repacked_direct = false;
    WhisperPackedMat lm_head_direct_mat;
    {
        const uint64_t lmoff = wbuf->offset_of(g.lm_head_w);
        std::lock_guard<std::mutex> lk(wbuf->mu);
        auto rit = wbuf->repacked_map.find(lmoff);
        if (rit != wbuf->repacked_map.end()) {
            const auto& meta = rit->second;
            if (meta.orig_type == g.lm_head_w->type &&
                meta.K == static_cast<uint32_t>(g.lm_head_w->ne[0]) &&
                meta.N == g.vocab && meta.E == 1u) {
                lm_head_repacked_direct = true;
                lm_head_direct_mat.is_dq2 = true;
                lm_head_direct_mat.weight_tag = kTagLayerWeights;
                lm_head_direct_mat.K = meta.K;
                lm_head_direct_mat.N_orig = meta.N;
                lm_head_direct_mat.N_pad = meta.N;
                lm_head_direct_mat.weight_bits = meta.weight_bits;
                lm_head_direct_mat.group_size = meta.group_size;
                lm_head_direct_mat.sym_zp_bf16 = meta.sym_zp_bf16;
                lm_head_direct_mat.w_offset = meta.w_offset;
                lm_head_direct_mat.w_hi_offset = (meta.weight_bits == 5u || meta.weight_bits == 6u)
                                                     ? (meta.w_offset + static_cast<uint64_t>(meta.N) * (meta.K / 2u))
                                                     : 0ULL;
                lm_head_direct_mat.q_offset = meta.q_offset;
            }
        }
    }
    const uint32_t vocab_pad = lm_head_repacked_direct ? g.vocab : align_up_u32(g.vocab, 16u);
    const bool mmap = ctx.opt_mmap_ion;

    // 1. Read cache_slots & attention_mask to determine exact active kv_len and kv_bucket
    std::vector<int32_t> slots(B, 0);
    uint32_t max_active_len = M_seq;
    if (g.is_static_cache) {
        const auto raw_slots = fetch_tensor_i64_flat(g.cache_slots);
        if (raw_slots.size() < B) return false;
        for (uint32_t b = 0; b < B; ++b) {
            int64_t sl = raw_slots[b];
            if (B > 1 && g.cache_steps > 0) sl = sl % static_cast<int64_t>(g.cache_steps);
            if (sl < 0 || sl >= static_cast<int64_t>(g.cache_steps)) return false;
            slots[b] = static_cast<int32_t>(sl);
            max_active_len = std::max(max_active_len, static_cast<uint32_t>(sl + 1));
        }
    }
    const uint32_t kv_bucket = align_up_u32(std::max(1u, max_active_len), 64u);

    // 2. Ensure AudioCausalModelSlab (weights + 1D F32 params + RoPE table)
    auto& cs = get_conformer_state(ctx);
    const uint64_t slab_key = mix_hash(g.slab_hash, wbuf->base_addr);
    auto sit = cs.audio_causal_slabs.find(slab_key);
    if (sit == cs.audio_causal_slabs.end()) {
        AudioCausalModelSlab slab;
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 7u + 3u);
        if (g.inp_proj_w) wreqs.push_back({g.inp_proj_w, 0u});
        for (const auto& ly : g.layers) {
            if (ly.qkv_w) {
                wreqs.push_back({ly.qkv_w, 0u});
            } else {
                wreqs.push_back({ly.q_w, 0u});
                wreqs.push_back({ly.k_w, 0u});
                wreqs.push_back({ly.v_w, 0u});
            }
            wreqs.push_back({ly.o_w, 0u});
            if (ly.gate_w) wreqs.push_back({ly.gate_w, 0u});
            wreqs.push_back({ly.up_w, 0u});
            wreqs.push_back({ly.down_w, 0u});
        }
        if (!lm_head_repacked_direct) {
            wreqs.push_back({g.lm_head_w, vocab_pad});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, slab_key, slab.wslab)) {
            return false;
        }
        if (lm_head_repacked_direct) {
            const uint64_t lkey = wbuf->offset_of(g.lm_head_w) ^ (static_cast<uint64_t>(vocab_pad) << 40);
            slab.wslab.entries.emplace(lkey, lm_head_direct_mat);
        }

        // Pack all 1D F32 weights (norms, QK-norms, biases) into slab.params_ion
        struct Blob { uint64_t off = 0; std::vector<float> vals; };
        std::vector<Blob> blobs;
        uint64_t cur = 0;
        auto stage = [&](const ggml_tensor* t, uint32_t pad_to = 0u) -> uint64_t {
            if (!t) return 0ULL;
            cur = align_up_sz(static_cast<size_t>(cur), 256u);
            const uint64_t off = cur;
            auto v = fetch_tensor_as_f32_flat(t);
            if (pad_to > v.size()) v.resize(pad_to, 0.0f);
            cur += v.size() * sizeof(float);
            blobs.push_back({off, std::move(v)});
            return off;
        };

        slab.off_inp_proj_b = stage(g.inp_proj_b);
        slab.layer_offs.resize(g.layers.size());
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto& lo = slab.layer_offs[il];
            lo.attn_nw = stage(ly.attn_norm_w);
            lo.attn_nb = stage(ly.attn_norm_b);
            lo.qkv_b = stage(ly.qkv_b);
            lo.q_b = stage(ly.q_b);
            lo.k_b = stage(ly.k_b);
            lo.v_b = stage(ly.v_b);
            lo.o_b = stage(ly.o_b);
            lo.q_nw = stage(ly.q_norm_w);
            lo.k_nw = stage(ly.k_norm_w);
            lo.ffn_nw = stage(ly.ffn_norm_w);
            lo.ffn_nb = stage(ly.ffn_norm_b);
            lo.gate_b = stage(ly.gate_b);
            lo.up_b = stage(ly.up_b);
            lo.down_b = stage(ly.down_b);
        }
        slab.off_final_nw = stage(g.final_norm_w);
        slab.off_final_nb = stage(g.final_norm_b);
        slab.off_final2_nw = stage(g.final2_norm_w);
        slab.off_final2_nb = stage(g.final2_norm_b);
        slab.off_lm_head_b = stage(g.lm_head_b, vocab_pad);

        cur = align_up_sz(static_cast<size_t>(std::max<uint64_t>(cur, 4096ULL)), 4096u);
        slab.params_ion = rt->alloc_ion(static_cast<size_t>(cur));
        for (const auto& b : blobs) {
            slab.params_ion.upload(b.vals.data(), b.vals.size() * sizeof(float), b.off);
        }

        if (g.layers[0].has_rope) {
            std::vector<float> ff;
            if (g.layers[0].rope.freq_factors) ff = fetch_tensor_as_f32_flat(g.layers[0].rope.freq_factors);
            build_rope_freq_table(g.layers[0].rope, ff.empty() ? nullptr : ff.data(), D, slab.rope_table);
            slab.has_rope_table = true;
        }
        sit = cs.audio_causal_slabs.emplace(slab_key, std::move(slab)).first;
    }
    auto& slab = sit->second;

    // 3. Ensure device-resident BF16 KV Shadow Cache
    const void* kv_key_k0 = g.is_static_cache
                                ? g.layers[0].cache_k->data
                                : (g.layers[0].k_cpy_cache_base ? g.layers[0].k_cpy_cache_base->data : nullptr);
    const void* kv_key_v0 = g.is_static_cache
                                ? g.layers[0].cache_v->data
                                : (g.layers[0].v_cpy_cache_base ? g.layers[0].v_cpy_cache_base->data : nullptr);
    const uint32_t need_max_seq = g.is_static_cache
                                      ? align_up_u32(std::max(g.cache_steps, kv_bucket), 64u)
                                      : (kv_key_k0
                                             ? align_up_u32(std::max<uint32_t>(static_cast<uint32_t>(g.layers[0].k_cpy_cache_base->ne[2]), kv_bucket), 64u)
                                             : align_up_u32(std::max(kv_bucket, 256u), 64u));
    const uint64_t sh_key = kv_key_k0
                                ? mix_hash(reinterpret_cast<uintptr_t>(kv_key_k0), reinterpret_cast<uintptr_t>(kv_key_v0))
                                : mix_hash(0xCAFE0001ULL, slab_key);
    auto& sh = cs.audio_kv_shadows[sh_key];
    if (!sh.valid || sh.n_layers != g.layers.size() || sh.batch != B ||
        sh.n_kv_heads != n_kv_heads || sh.head_dim != D || sh.max_seq < need_max_seq) {
        rt->sync_if_inflight();
        sh.ggml_k0_data = kv_key_k0;
        sh.ggml_v0_data = kv_key_v0;
        sh.n_layers = static_cast<uint32_t>(g.layers.size());
        sh.batch = B;
        sh.n_kv_heads = n_kv_heads;
        sh.head_dim = D;
        sh.max_seq = need_max_seq;
        sh.half_kv_bytes = align_up_sz(static_cast<size_t>(n_kv_heads) * need_max_seq * D * sizeof(uint16_t), 4096u);
        sh.stream_stride = 2ULL * sh.half_kv_bytes;
        sh.layer_stride = static_cast<uint64_t>(B) * sh.stream_stride;
        sh.kv_ion = rt->alloc_ion(static_cast<size_t>(sh.n_layers * sh.layer_stride));
        // Zero-initialize KV shadow so padded slots [valid..kv_bucket) never hold ION NaN poison!
        {
            const size_t total_kv_bytes = static_cast<size_t>(sh.n_layers * sh.layer_stride);
            uint8_t* kp = mmap ? static_cast<uint8_t*>(sh.kv_ion.map()) : nullptr;
            if (kp) {
                std::memset(kp, 0, total_kv_bytes);
                sh.kv_ion.flush(0, total_kv_bytes);
            } else {
                std::vector<uint8_t> zeros(std::min<size_t>(total_kv_bytes, 4u * 1024u * 1024u), 0u);
                for (size_t off = 0; off < total_kv_bytes; off += zeros.size()) {
                    sh.kv_ion.upload(zeros.data(), std::min(zeros.size(), total_kv_bytes - off), off);
                }
            }
        }
        sh.last_slot = -1;
        sh.valid = true;
    }

    // Sync KV prefix from GGML cache only when necessary
    if (g.is_static_cache) {
        const bool coherent_b1 = (B == 1u && sh.last_slot >= 0 && slots[0] == sh.last_slot + 1);
        if (!coherent_b1) {
            for (uint32_t il = 0; il < g.layers.size(); ++il) {
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t prefix = static_cast<uint32_t>(slots[b]);
                    upload_ggml_kv_prefix_to_shadow(g.layers[il].cache_k, false, sh, il, b, prefix, mmap);
                    upload_ggml_kv_prefix_to_shadow(g.layers[il].cache_v, true, sh, il, b, prefix, mmap);
                }
            }
        }
    }

    // 4. Lookup or compile 1-Launch StaticProgram for (slab_key, M_seq, B, kv_bucket, sub256, max_seq, topology)
    uint32_t sub256_key = 0;
    if (g.is_static_cache) {
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t rem = static_cast<uint32_t>((static_cast<uint64_t>(slots[b]) * D * 2ULL) & 255ULL);
            sub256_key = (sub256_key << 2) | (rem / 64u);
        }
    }
    uint64_t pkey = mix_hash(slab_key, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());
    pkey = mix_hash(pkey, (static_cast<uint64_t>(M_seq) << 32) | (static_cast<uint64_t>(B) << 24) |
                          (g.is_static_cache ? 1ULL : 0ULL) | (g.slice_last_step ? 2ULL : 0ULL));
    pkey = mix_hash(pkey, (static_cast<uint64_t>(kv_bucket) << 32) | sh.max_seq);
    pkey = mix_hash(pkey, sub256_key);

    auto pit = cs.audio_causal_progs.find(pkey);
    if (pit == cs.audio_causal_progs.end()) {
        if (cs.audio_causal_progs.size() >= ConformerBackendState::kMaxAudioCausalProgs &&
            !cs.audio_causal_prog_lru.empty()) {
            rt->sync_if_inflight();
            cs.audio_causal_progs.erase(cs.audio_causal_prog_lru.front());
            cs.audio_causal_prog_lru.pop_front();
        }

        AudioCausalDecProg prog;
        prog.M = M_total;
        prog.kv_bucket = kv_bucket;
        prog.vocab_pad = vocab_pad;

        uint32_t max_ffn = 0;
        for (const auto& ly : g.layers) max_ffn = std::max(max_ffn, ly.ffn_size);

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        const uint64_t off_raw_in = g.inp_proj_w ? alloc_bf16(static_cast<uint64_t>(M_total) * g.H_in) : 0ULL;
        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(M_total) * H);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(M_total) * H);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(M_total) * H);
        const uint64_t off_qkv = alloc_bf16(static_cast<uint64_t>(M_total) * (q_dim + 2u * kv_dim) + 512u);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(M_total) * q_dim);
        const uint64_t off_gate = alloc_bf16(static_cast<uint64_t>(M_total) * max_ffn);
        const uint64_t off_up = alloc_bf16(static_cast<uint64_t>(M_total) * max_ffn);
        const uint32_t M_head = g.slice_last_step ? B : M_total;
        const uint64_t off_logits = alloc_bf16(static_cast<uint64_t>(M_head) * vocab_pad);

        prog.off_in = g.inp_proj_w ? off_raw_in : off_hidden;
        prog.off_hidden_out = off_norm;
        prog.off_logits_out = off_logits;
        prog.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));
        if (mmap) prog.act_ion.map();

        uint64_t dyn_cur = 0;
        if (slab.has_rope_table) {
            const size_t cs_bytes = static_cast<size_t>(M_total) * (D / 2u) * sizeof(float);
            prog.off_rope_cos = dyn_cur;
            dyn_cur += align_up_sz(cs_bytes, 4096u);
            prog.off_rope_sin = dyn_cur;
            dyn_cur += align_up_sz(cs_bytes, 4096u);
        }
        prog.off_attn_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(M_total) * kv_bucket * sizeof(float), 4096u);
        prog.dyn_ion = rt->alloc_ion(static_cast<size_t>(std::max<uint64_t>(dyn_cur, 4096ULL)));
        if (mmap) prog.dyn_ion.map();

        constexpr uint8_t kTagAct = 4u;
        constexpr uint8_t kTagKvRead = 5u;
        constexpr uint8_t kTagKvWrite = 7u;
        constexpr uint8_t kTagParams = 19u;
        constexpr uint8_t kTagDyn = 10u;

        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());

        auto emit_ac_linear = [&](uint32_t M_rows, uint64_t in_off, uint64_t out_off,
                                  const ggml_tensor* w_t, uint32_t N_pad_req,
                                  uint64_t b_off, bool has_b,
                                  MatMulPostAct post_act = MatMulPostAct::None) {
            const auto& mat = find_whisper_mat(slab.wslab, wbuf, w_t, N_pad_req);
            if (mat.is_dq2) {
                Dq2MatMulConfig mm;
                mm.M = M_rows;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.group_size = mat.group_size;
                mm.weight_bits = mat.weight_bits;
                mm.weight_signed = false;
                mm.sym_zp_bf16 = mat.sym_zp_bf16;
                mm.tag_input = kTagAct;
                mm.offset_input = in_off;
                mm.tag_output = kTagAct;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.offset_weight_hi = mat.w_hi_offset;
                mm.tag_scale_zp = mat.weight_tag;
                mm.offset_scale_zp = mat.q_offset;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
                if (has_b) {
                    BiasAddConfig ba;
                    ba.M = M_rows;
                    ba.N = mat.N_pad;
                    ba.tag_input = kTagAct;
                    ba.offset_input = out_off;
                    ba.tag_bias = kTagParams;
                    ba.offset_bias = b_off;
                    ba.tag_output = kTagAct;
                    ba.offset_output = out_off;
                    ba.emit_end_barrier = true;
                    ba.barrier_msg_id = take_msg();
                    emit_bias_add_4core(cmd, ba);
                }
                if (post_act == MatMulPostAct::GeluTanh || post_act == MatMulPostAct::GeluErf) {
                    GeluConfig gc;
                    gc.M = M_rows;
                    gc.N = mat.N_pad;
                    gc.gelu_erf = (post_act == MatMulPostAct::GeluErf);
                    gc.tag_input = kTagAct;
                    gc.tag_output = kTagAct;
                    gc.offset_input = out_off;
                    gc.offset_output = out_off;
                    gc.emit_end_barrier = true;
                    gc.barrier_msg_id = take_msg();
                    emit_gelu_4core(cmd, gc);
                }
            } else {
                Bf16MatMulConfig mm;
                mm.M = M_rows;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.tag_input = kTagAct;
                mm.offset_input = in_off;
                mm.tag_output = kTagAct;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.has_bias = has_b;
                mm.tag_bias = kTagParams;
                mm.offset_bias = b_off;
                mm.post_act = post_act;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            }
        };

        auto emit_ac_multi_linear = [&](uint32_t M_rows, uint64_t in_off,
                                        const std::vector<std::tuple<const ggml_tensor*, uint64_t, uint64_t, bool>>& projs) {
            bool all_dq2 = true;
            for (const auto& p : projs) {
                if (!find_whisper_mat(slab.wslab, wbuf, std::get<0>(p)).is_dq2) {
                    all_dq2 = false;
                    break;
                }
            }
            if (all_dq2 && projs.size() >= 2u) {
                Dq2MultiMatMulConfig mm;
                mm.M = M_rows;
                mm.K = find_whisper_mat(slab.wslab, wbuf, std::get<0>(projs[0])).K;
                mm.tag_input = kTagAct;
                mm.offset_input = in_off;
                mm.emit_barriers = false;
                for (const auto& p : projs) {
                    const auto& m = find_whisper_mat(slab.wslab, wbuf, std::get<0>(p));
                    Dq2MultiProjSpec pr;
                    pr.N = m.N_pad;
                    pr.group_size = m.group_size;
                    pr.weight_bits = m.weight_bits;
                    pr.weight_signed = false;
                    pr.sym_zp_bf16 = m.sym_zp_bf16;
                    pr.tag_output = kTagAct;
                    pr.offset_output = std::get<1>(p);
                    pr.tag_weight = m.weight_tag;
                    pr.offset_weight = m.w_offset;
                    pr.offset_weight_hi = m.w_hi_offset;
                    pr.tag_scale_zp = m.weight_tag;
                    pr.offset_scale_zp = m.q_offset;
                    pr.has_bias = std::get<3>(p);
                    pr.tag_bias = kTagParams;
                    pr.offset_bias = std::get<2>(p);
                    mm.projs.push_back(pr);
                }
                emit_dq2_multi_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            } else {
                for (const auto& p : projs) {
                    emit_ac_linear(M_rows, in_off, std::get<1>(p), std::get<0>(p), 0u,
                                   std::get<2>(p), std::get<3>(p));
                }
            }
        };

        auto emit_ac_norm = [&](uint64_t in_off, uint64_t out_off, uint64_t w_off, uint64_t b_off,
                                bool has_b, float eps, bool is_ln) {
            if (is_ln) {
                LayerNormConfig ln;
                ln.M = M_total;
                ln.hidden = H;
                ln.eps = eps;
                ln.has_bias = has_b;
                ln.tag_input = kTagAct;
                ln.offset_input = in_off;
                ln.tag_weight = kTagParams;
                ln.offset_weight = w_off;
                ln.tag_bias = kTagParams;
                ln.offset_bias = b_off;
                ln.tag_output = kTagAct;
                ln.offset_output = out_off;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = take_msg();
                emit_layernorm_4core(cmd, ln);
            } else {
                RmsNormConfig rn;
                rn.M = M_total;
                rn.hidden = H;
                rn.eps = eps;
                rn.has_weight = true;
                rn.tag_input = kTagAct;
                rn.offset_input = in_off;
                rn.tag_weight = kTagParams;
                rn.offset_weight = w_off;
                rn.tag_output = kTagAct;
                rn.offset_output = out_off;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, rn);
            }
        };

        auto emit_ac_res_norm = [&](uint64_t a_off, uint64_t b_off, uint64_t h_out, uint64_t n_out,
                                    uint64_t w_off, uint64_t bias_off, bool has_b, float eps, bool is_ln) {
            if (is_ln) {
                ResidualLayerNormConfig rln;
                rln.M = M_total;
                rln.hidden = H;
                rln.eps = eps;
                rln.has_bias = has_b;
                rln.tag_a = kTagAct;
                rln.offset_a = a_off;
                rln.tag_b = kTagAct;
                rln.offset_b = b_off;
                rln.tag_weight = kTagParams;
                rln.offset_weight = w_off;
                rln.tag_bias = kTagParams;
                rln.offset_bias = bias_off;
                rln.tag_hidden_out = kTagAct;
                rln.offset_hidden_out = h_out;
                rln.tag_norm_out = kTagAct;
                rln.offset_norm_out = n_out;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = take_msg();
                emit_residual_layernorm_4core(cmd, rln);
            } else {
                ResidualRmsNormConfig rrn;
                rrn.M = M_total;
                rrn.hidden = H;
                rrn.eps = eps;
                rrn.tag_a = kTagAct;
                rrn.offset_a = a_off;
                rrn.tag_b = kTagAct;
                rrn.offset_b = b_off;
                rrn.tag_weight = kTagParams;
                rrn.offset_weight = w_off;
                rrn.tag_hidden_out = kTagAct;
                rrn.offset_hidden_out = h_out;
                rrn.tag_norm_out = kTagAct;
                rrn.offset_norm_out = n_out;
                rrn.emit_end_barrier = true;
                rrn.barrier_msg_id = take_msg();
                emit_residual_rmsnorm_4core(cmd, rrn);
            }
        };

        // Optional input projection (e.g. CodePredictor 2048 -> 1024)
        if (g.inp_proj_w) {
            emit_ac_linear(M_total, off_raw_in, off_hidden, g.inp_proj_w, 0u,
                           slab.off_inp_proj_b, g.inp_proj_b != nullptr);
        }

        // Layer 0 input norm
        emit_ac_norm(off_hidden, off_norm, slab.layer_offs[0].attn_nw, slab.layer_offs[0].attn_nb,
                     g.layers[0].attn_norm_b != nullptr, g.layers[0].attn_norm_eps, g.layers[0].attn_is_ln);

        // Transformer layers 0 .. L-1
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            const auto& lo = slab.layer_offs[il];

            // QKV projection
            const bool packed_qkv = (ly.qkv_w != nullptr);
            uint64_t off_q = off_qkv;
            uint64_t off_k = 0, off_v = 0;
            uint32_t q_stride = 0, kv_stride = 0;
            if (packed_qkv) {
                emit_ac_linear(M_total, off_norm, off_qkv, ly.qkv_w, 0u, lo.qkv_b, ly.qkv_b != nullptr);
                off_k = off_qkv + static_cast<uint64_t>(q_dim) * 2ULL;
                off_v = off_qkv + static_cast<uint64_t>(q_dim + kv_dim) * 2ULL;
                q_stride = q_dim + 2u * kv_dim;
                kv_stride = q_stride;
            } else {
                off_k = off_qkv + align_up_sz(static_cast<size_t>(M_total) * q_dim * 2u, 256u);
                off_v = off_k + align_up_sz(static_cast<size_t>(M_total) * kv_dim * 2u, 256u);
                emit_ac_multi_linear(M_total, off_norm, {
                    {ly.q_w, off_q, lo.q_b, ly.q_b != nullptr},
                    {ly.k_w, off_k, lo.k_b, ly.k_b != nullptr},
                    {ly.v_w, off_v, lo.v_b, ly.v_b != nullptr},
                });
            }

            // Fused QK-Norm + RoPE + KV Cache Write + GQA Online FlashAttention
            {
                GqaAttentionConfig ga;
                ga.M = M_total;
                ga.kv_bucket = kv_bucket;
                ga.max_seq = sh.max_seq;
                ga.n_heads = n_heads;
                ga.n_kv_heads = n_kv_heads;
                ga.head_dim = D;
                ga.rotary_dim = ly.has_rope ? static_cast<uint32_t>(ly.rope.n_dims) : 0u;
                ga.has_rope = ly.has_rope;
                ga.rope_interleaved = ly.has_rope && (ly.rope.mode == GGML_ROPE_TYPE_NORMAL);
                ga.attn_scale = ly.attn_scale;
                ga.has_qk_norm = (ly.q_norm_w != nullptr && ly.k_norm_w != nullptr);
                ga.rms_eps = ly.qk_norm_eps;
                ga.n_streams = B;
                ga.tag_q = kTagAct;
                ga.tag_k = kTagAct;
                ga.tag_v = kTagAct;
                ga.tag_out = kTagAct;
                ga.offset_q = off_q;
                ga.offset_k = off_k;
                ga.offset_v = off_v;
                ga.offset_out = off_attn_out;
                ga.q_row_stride_elems = q_stride;
                ga.kv_row_stride_elems = kv_stride;
                ga.tag_qk_norm_w = kTagParams;
                ga.offset_q_norm_w = lo.q_nw;
                ga.offset_k_norm_w = lo.k_nw;

                const uint64_t lbase = static_cast<uint64_t>(il) * sh.layer_stride;
                ga.tag_kv_k_read = kTagKvRead;
                ga.tag_kv_v_read = kTagKvRead;
                ga.offset_kv_k_read = lbase;
                ga.offset_kv_v_read = lbase + sh.half_kv_bytes;
                ga.kv_read_stream_stride = sh.stream_stride;

                if (g.is_static_cache) {
                    if (B == 1u) {
                        ga.tag_kv_k_write = kTagKvWrite;
                        ga.tag_kv_v_write = kTagKvWrite;
                        ga.offset_kv_k_write = lbase;
                        ga.offset_kv_v_write = lbase + sh.half_kv_bytes;
                        ga.kv_write_sub256_offs[0] = static_cast<uint16_t>((static_cast<uint64_t>(slots[0]) * D * 2ULL) & 255ULL);
                    } else {
                        ga.per_token_kv_write = true;
                        ga.offset_kv_k_write = lbase;
                        ga.offset_kv_v_write = lbase + sh.half_kv_bytes;
                        for (uint32_t b = 0; b < B && b < GqaAttentionConfig::kMaxTagStreams; ++b) {
                            ga.kv_write_tags[b] = static_cast<uint8_t>(22u + b);
                            ga.kv_write_sub256_offs[b] = static_cast<uint16_t>((static_cast<uint64_t>(slots[b]) * D * 2ULL) & 255ULL);
                        }
                    }
                } else {
                    // Prefill writes at pos 0 directly into kTagKvRead
                    ga.tag_kv_k_write = kTagKvRead;
                    ga.tag_kv_v_write = kTagKvRead;
                    ga.offset_kv_k_write = lbase;
                    ga.offset_kv_v_write = lbase + sh.half_kv_bytes;
                }

                ga.tag_rope_mask = kTagDyn;
                ga.offset_rope_cos = prog.off_rope_cos;
                ga.offset_rope_sin = prog.off_rope_sin;
                ga.offset_attn_mask = prog.off_attn_mask;
                ga.emit_end_barrier = true;
                ga.barrier_msg_id = take_msg();
                emit_gqa_attention_4core(cmd, ga);
            }

            // O projection + Fused Residual + Post-Norm
            emit_ac_linear(M_total, off_attn_out, off_proj_tmp, ly.o_w, 0u, lo.o_b, ly.o_b != nullptr);
            emit_ac_res_norm(off_hidden, off_proj_tmp, off_hidden, off_norm,
                             lo.ffn_nw, lo.ffn_nb, ly.ffn_norm_b != nullptr, ly.ffn_norm_eps, ly.ffn_is_ln);

            // FFN
            if (ly.is_swiglu) {
                emit_ac_multi_linear(M_total, off_norm, {
                    {ly.gate_w, off_gate, lo.gate_b, ly.gate_b != nullptr},
                    {ly.up_w, off_up, lo.up_b, ly.up_b != nullptr},
                });
                SwiGluConfig sg;
                sg.M = M_total;
                sg.ffn_size = ly.ffn_size;
                sg.act = GluAct::Silu;
                sg.tag_gate = kTagAct;
                sg.offset_gate = off_gate;
                sg.tag_up = kTagAct;
                sg.offset_up = off_up;
                sg.tag_output = kTagAct;
                sg.offset_output = off_gate;
                sg.emit_end_barrier = true;
                sg.barrier_msg_id = take_msg();
                emit_swiglu_4core(cmd, sg);
                emit_ac_linear(M_total, off_gate, off_proj_tmp, ly.down_w, 0u, lo.down_b, ly.down_b != nullptr);
            } else {
                emit_ac_linear(M_total, off_norm, off_up, ly.up_w, 0u, lo.up_b, ly.up_b != nullptr,
                               ly.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh);
                emit_ac_linear(M_total, off_up, off_proj_tmp, ly.down_w, 0u, lo.down_b, ly.down_b != nullptr);
            }

            // Fuse Residual Add with NEXT layer's input norm OR Final Norm!
            if (il + 1u < g.layers.size()) {
                const auto& nly = g.layers[il + 1u];
                const auto& nlo = slab.layer_offs[il + 1u];
                emit_ac_res_norm(off_hidden, off_proj_tmp, off_hidden, off_norm,
                                 nlo.attn_nw, nlo.attn_nb, nly.attn_norm_b != nullptr,
                                 nly.attn_norm_eps, nly.attn_is_ln);
            } else {
                emit_ac_res_norm(off_hidden, off_proj_tmp, off_hidden, off_norm,
                                 slab.off_final_nw, slab.off_final_nb, g.final_norm_b != nullptr,
                                 g.final_norm_eps, g.final_is_ln);
            }
        }

        // Optional second Final LayerNorm
        if (g.final2_norm_w) {
            emit_ac_norm(off_norm, off_norm, slab.off_final2_nw, slab.off_final2_nb,
                         g.final2_norm_b != nullptr, g.final2_norm_eps, g.final2_is_ln);
        }

        // LM Head (LastStep slice if g.slice_last_step && B == 1 && M_seq > 1)
        const uint64_t head_in_off = (g.slice_last_step && B == 1u && M_seq > 1u)
                                         ? (off_norm + static_cast<uint64_t>(M_seq - 1u) * H * 2ULL)
                                         : off_norm;
        emit_ac_linear(M_head, head_in_off, off_logits, g.lm_head_w, vocab_pad,
                       slab.off_lm_head_b, g.lm_head_b != nullptr);

        cmd.finalize();
        prog.prog = detail::StaticProgram::upload(*rt, cmd, mmap);
        pit = cs.audio_causal_progs.emplace(pkey, std::move(prog)).first;
        cs.audio_causal_prog_lru.push_back(pkey);
    }
    auto& prog = pit->second;

    // 5. Stage per-step inputs (hidden/embedding + RoPE cos/sin + attention mask)
    {
        std::vector<float> inp_f32;
        if (g.input_emb) {
            inp_f32 = fetch_tensor_as_f32_flat(g.input_emb);
        } else {
            // GET_ROWS(tok_emb_w, tok_ids) + GET_ROWS(pos_emb_w, pos_ids)
            const auto tids = fetch_tensor_i64_flat(g.tok_ids);
            const auto pids = fetch_tensor_i64_flat(g.pos_ids);
            if (tids.size() < M_total || pids.size() < M_total) return false;
            inp_f32.resize(static_cast<size_t>(M_total) * H, 0.0f);
            auto read_row = [&](const ggml_tensor* emb, int64_t row, float* dst, bool add) {
                const size_t row_bytes = static_cast<size_t>(emb->nb[1]);
                const size_t off = static_cast<size_t>(row) * row_bytes;
                std::vector<uint8_t> raw(row_bytes);
                if (emb->buffer && !ggml_backend_buffer_is_host(emb->buffer)) {
                    BufferContext* bctx = find_buffer(emb->buffer);
                    if (bctx) bctx->read_raw(bctx->offset_of(emb) + off, raw.data(), row_bytes);
                } else if (emb->data) {
                    std::memcpy(raw.data(), reinterpret_cast<const uint8_t*>(emb->data) + off, row_bytes);
                }
                std::vector<float> tmp(H, 0.0f);
                if (emb->type == GGML_TYPE_F32) {
                    std::memcpy(tmp.data(), raw.data(), H * sizeof(float));
                } else if (emb->type == GGML_TYPE_F16) {
                    const auto* p16 = reinterpret_cast<const uint16_t*>(raw.data());
                    for (uint32_t j = 0; j < H; ++j) tmp[j] = f16_to_f32(p16[j]);
                } else if (emb->type == GGML_TYPE_BF16) {
                    bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(raw.data()), tmp.data(), H);
                } else {
                    // Quantized embedding row (e.g. Q8_0 / Q4_K)
                    const auto* traits = ggml_get_type_traits(emb->type);
                    if (traits && traits->to_float) {
                        traits->to_float(raw.data(), tmp.data(), static_cast<int64_t>(H));
                    }
                }
                if (add) {
                    for (uint32_t j = 0; j < H; ++j) dst[j] += tmp[j];
                } else {
                    std::memcpy(dst, tmp.data(), H * sizeof(float));
                }
            };
            for (uint32_t m = 0; m < M_total; ++m) {
                read_row(g.tok_emb_w, tids[m], inp_f32.data() + static_cast<size_t>(m) * H, false);
                read_row(g.pos_emb_w, pids[m], inp_f32.data() + static_cast<size_t>(m) * H, true);
            }
        }
        upload_f32_as_bf16_slice(prog.act_ion, prog.off_in, inp_f32.data(), inp_f32.size(), mmap);
    }

    if (slab.has_rope_table) {
        std::vector<int32_t> pos(M_total, 0);
        if (g.rope_positions) {
            const auto raw_pos = fetch_tensor_i64_flat(g.rope_positions);
            for (uint32_t i = 0; i < M_total && i < raw_pos.size(); ++i) {
                pos[i] = static_cast<int32_t>(raw_pos[i]);
            }
        } else {
            for (uint32_t i = 0; i < M_total; ++i) pos[i] = static_cast<int32_t>(i);
        }
        const size_t cs_elems = static_cast<size_t>(M_total) * (D / 2u);
        std::vector<float> cos_buf(cs_elems), sin_buf(cs_elems);
        compute_ggml_rope_cos_sin_fast(slab.rope_table, pos.data(), M_total, cos_buf.data(), sin_buf.data());
        prog.dyn_ion.upload(cos_buf.data(), cs_elems * sizeof(float), prog.off_rope_cos);
        prog.dyn_ion.upload(sin_buf.data(), cs_elems * sizeof(float), prog.off_rope_sin);
    }

    {
        std::vector<float> mask(static_cast<size_t>(M_total) * kv_bucket, -1e9f);
        if (g.is_static_cache) {
            if (g.attention_mask) {
                const auto raw_m = fetch_tensor_as_f32_flat(g.attention_mask);
                const uint32_t m_cols = static_cast<uint32_t>(g.attention_mask->ne[0]);
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t lim = std::min(kv_bucket, m_cols);
                    for (uint32_t j = 0; j < lim; ++j) {
                        const float v = raw_m[static_cast<size_t>(b) * m_cols + j];
                        mask[static_cast<size_t>(b) * kv_bucket + j] = (std::isfinite(v) && v > -1e9f) ? v : -1e9f;
                    }
                }
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    for (int32_t j = 0; j <= slots[b]; ++j) {
                        mask[static_cast<size_t>(b) * kv_bucket + j] = 0.0f;
                    }
                }
            }
        } else {
            // Causal prefill mask [M_seq, kv_bucket]
            for (uint32_t i = 0; i < M_seq; ++i) {
                for (uint32_t j = 0; j <= i; ++j) {
                    mask[static_cast<size_t>(i) * kv_bucket + j] = 0.0f;
                }
            }
        }
        prog.dyn_ion.upload(mask.data(), mask.size() * sizeof(float), prog.off_attn_mask);
    }

    // 6. Launch single 1-Launch NPU program!
    {
        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({prog.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
        req.inputs.push_back({sh.kv_ion.device_addr(), make_tagged_addr(5u, 0), 0});
        if (g.is_static_cache) {
            if (B == 1u) {
                const uint64_t w_addr = (sh.kv_ion.device_addr() + static_cast<uint64_t>(slots[0]) * D * 2ULL) & ~255ULL;
                req.inputs.push_back({w_addr, make_tagged_addr(7u, 0), 0});
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    const uint64_t w_addr = (sh.kv_ion.device_addr() +
                                             static_cast<uint64_t>(b) * sh.stream_stride +
                                             static_cast<uint64_t>(slots[b]) * D * 2ULL) & ~255ULL;
                    req.inputs.push_back({w_addr, make_tagged_addr(static_cast<uint8_t>(22u + b), 0), 0});
                }
            }
        }
        req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({slab.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
        req.inputs.push_back({slab.params_ion.device_addr(), make_tagged_addr(19u, 0), 0});
        req.inputs.push_back({prog.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
        req.outputs.push_back({prog.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
        req.outputs.push_back({sh.kv_ion.device_addr(), make_tagged_addr(5u, 0), 0});
        prog.prog.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }

    // 7. Read back logits (+ optional last_hidden) & sync updated KV rows to GGML tensors
    {
        const uint32_t M_head = g.slice_last_step ? B : M_total;
        std::vector<float> logits_f32(static_cast<size_t>(M_head) * g.vocab);
        if (vocab_pad == g.vocab) {
            download_bf16_as_f32_slice(prog.act_ion, prog.off_logits_out, logits_f32.data(), logits_f32.size(), mmap);
        } else {
            std::vector<float> tmp_pad(static_cast<size_t>(M_head) * vocab_pad);
            download_bf16_as_f32_slice(prog.act_ion, prog.off_logits_out, tmp_pad.data(), tmp_pad.size(), mmap);
            for (uint32_t m = 0; m < M_head; ++m) {
                std::memcpy(logits_f32.data() + static_cast<size_t>(m) * g.vocab,
                            tmp_pad.data() + static_cast<size_t>(m) * vocab_pad,
                            static_cast<size_t>(g.vocab) * sizeof(float));
            }
        }
        store_f32_to_tensor(g.logits_out, logits_f32);

        if (g.hidden_out) {
            const uint32_t h_rows = static_cast<uint32_t>(ggml_nelements(g.hidden_out) / H);
            const uint64_t h_off = (h_rows == 1u && M_total > 1u)
                                       ? (prog.off_hidden_out + static_cast<uint64_t>(M_total - 1u) * H * 2ULL)
                                       : prog.off_hidden_out;
            std::vector<float> h_f32(static_cast<size_t>(h_rows) * H);
            download_bf16_as_f32_slice(prog.act_ion, h_off, h_f32.data(), h_f32.size(), mmap);
            store_f32_to_tensor(g.hidden_out, h_f32);
        }
    }

    if (g.is_static_cache) {
        for (uint32_t il = 0; il < g.layers.size(); ++il) {
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t sl = static_cast<uint32_t>(slots[b]);
                writeback_shadow_kv_to_ggml(g.layers[il].cache_k, false, sh, il, b, sl, sl, 1u, false, mmap);
                writeback_shadow_kv_to_ggml(g.layers[il].cache_v, true, sh, il, b, sl, sl, 1u, false, mmap);
            }
        }
        if (B == 1u) sh.last_slot = slots[0];
    } else {
        for (uint32_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            if (ly.k_export_dst) {
                const bool is_hm = (ly.k_cpy_cache_base == nullptr) &&
                                   (ly.k_export_dst->ne[1] == static_cast<int64_t>(M_seq)) &&
                                   (ly.k_export_dst->ne[2] == static_cast<int64_t>(n_kv_heads));
                const ggml_tensor* target = ly.k_cpy_cache_base ? ly.k_cpy_cache_base : ly.k_export_dst;
                writeback_shadow_kv_to_ggml(target, false, sh, il, 0u, 0u, 0u, M_seq, is_hm, mmap);
            }
            if (ly.v_export_dst) {
                const bool is_hm = (ly.v_cpy_cache_base == nullptr) &&
                                   (ly.v_export_dst->ne[1] == static_cast<int64_t>(M_seq)) &&
                                   (ly.v_export_dst->ne[2] == static_cast<int64_t>(n_kv_heads));
                const ggml_tensor* target = ly.v_cpy_cache_base ? ly.v_cpy_cache_base : ly.v_export_dst;
                writeback_shadow_kv_to_ggml(target, true, sh, il, 0u, 0u, 0u, M_seq, is_hm, mmap);
            }
        }
        if (B == 1u && kv_key_k0 != nullptr) {
            sh.last_slot = static_cast<int32_t>(M_seq) - 1;
        }
    }

    if (ctx.debug && ctx.stats.llm_fused_calls < 8) {
        std::fprintf(stderr,
                     "[cv84x6-audio] FUSED AudioCausalDecoder: L=%zu B=%u M=%u H=%u->%u heads=%u/%u D=%u kv=%u static=%d hid=%d slice=%d\n",
                     g.layers.size(), B, M_seq, g.H_in, H, n_heads, n_kv_heads, D, kv_bucket,
                     g.is_static_cache ? 1 : 0, g.hidden_out ? 1 : 0, g.slice_last_step ? 1 : 0);
    }
    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ============================================================================
// Phase 2B: Pure-Topology 1-Launch Audio U-Net DiT + WaveNet CFM Estimator
//   Accelerates IndexTTS-2.5 S2Mel CFM (13L U-Net DiT + 8L WaveNet + Final)
//   into 1 launch per Euler step (25 launches total vs ~14,000, 0 CPU fallbacks).
// ============================================================================

struct MatchedAdaRmsNorm {
    const ggml_tensor* norm_w = nullptr;
    float eps = 1e-5f;
    const ggml_tensor* mod_w = nullptr;
    const ggml_tensor* mod_b = nullptr;
};

struct MatchedDitLayer {
    const ggml_tensor* skip_w = nullptr;
    const ggml_tensor* skip_b = nullptr;
    const ggml_tensor* skip_src = nullptr;
    MatchedAdaRmsNorm attn_norm;
    const ggml_tensor* qkv_w = nullptr;
    const ggml_tensor* o_w = nullptr;
    RopeOpSpec rope;
    float attn_scale = 0.0f;
    MatchedAdaRmsNorm ffn_norm;
    const ggml_tensor* ffn_w1 = nullptr; // gate
    const ggml_tensor* ffn_w3 = nullptr; // up
    const ggml_tensor* ffn_w2 = nullptr; // down
    uint32_t ffn_size = 0;
};

struct MatchedWaveNetLayer {
    const ggml_tensor* in_w = nullptr;
    const ggml_tensor* in_b = nullptr;
    const ggml_tensor* res_skip_w = nullptr;
    const ggml_tensor* res_skip_b = nullptr;
    uint32_t kernel_size = 5;
    uint32_t pad = 2;
};

struct MatchedAudioDitCfmGraph {
    const ggml_tensor* x_bct = nullptr;
    const ggml_tensor* prompt_bct = nullptr;
    const ggml_tensor* cond_btc = nullptr;
    const ggml_tensor* style_bc = nullptr;
    const ggml_tensor* timestep_b = nullptr;
    const ggml_tensor* positions = nullptr;
    const ggml_tensor* output_bct = nullptr;

    const ggml_tensor* t1_freqs = nullptr;
    const ggml_tensor* t1_w0 = nullptr;
    const ggml_tensor* t1_b0 = nullptr;
    const ggml_tensor* t1_w2 = nullptr;
    const ggml_tensor* t1_b2 = nullptr;
    const ggml_tensor* t2_freqs = nullptr;
    const ggml_tensor* t2_w0 = nullptr;
    const ggml_tensor* t2_b0 = nullptr;
    const ggml_tensor* t2_w2 = nullptr;
    const ggml_tensor* t2_b2 = nullptr;

    const ggml_tensor* cond_proj_w = nullptr;
    const ggml_tensor* cond_proj_b = nullptr;
    const ggml_tensor* cond_x_merge_w = nullptr;
    const ggml_tensor* cond_x_merge_b = nullptr;

    std::vector<MatchedDitLayer> dit_layers;
    std::vector<int> skip_from_layer; // -1 if no skip, else source layer index

    MatchedAdaRmsNorm dit_norm;
    const ggml_tensor* skip_linear_w = nullptr;
    const ggml_tensor* skip_linear_b = nullptr;
    const ggml_tensor* conv1_w = nullptr;
    const ggml_tensor* conv1_b = nullptr;
    const ggml_tensor* res_proj_w = nullptr;
    const ggml_tensor* res_proj_b = nullptr;

    const ggml_tensor* wn_cond_w = nullptr;
    const ggml_tensor* wn_cond_b = nullptr;
    std::vector<MatchedWaveNetLayer> wn_layers;

    const ggml_tensor* final_mod_w = nullptr;
    const ggml_tensor* final_mod_b = nullptr;
    float final_ln_eps = 1e-6f;
    const ggml_tensor* final_lin_w = nullptr;
    const ggml_tensor* final_lin_b = nullptr;
    const ggml_tensor* conv2_w = nullptr;
    const ggml_tensor* conv2_b = nullptr;

    uint32_t B = 0, T = 0, H = 0, mel_dim = 0, style_dim = 0;
    uint32_t n_heads = 0, head_dim = 0;
    uint64_t hash = 0;
};

// Match Conv1d(w, x) [+ bias]: GGML_OP_MUL_MAT(IM2COL(w, x), w) or GGML_OP_CONV_1D
bool ac_match_conv1d(const ggml_tensor* node, const ggml_tensor*& out_x,
                     const ggml_tensor*& out_w, const ggml_tensor*& out_b,
                     uint32_t& out_k) noexcept {
    out_x = out_w = out_b = nullptr;
    out_k = 1;
    if (!node) return false;
    auto unwrap_weight = [](const ggml_tensor* t) -> const ggml_tensor* {
        for (int i = 0; i < 8 && t; ++i) {
            if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_CONT ||
                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_DUP ||
                t->op == GGML_OP_CPY) {
                t = t->src[0];
            } else {
                break;
            }
        }
        return t;
    };
    const ggml_tensor* cur = ac_strip_reshape_cont(node);
    if (cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        if (const ggml_tensor* b1 = ac_extract_1d_leaf(cur->src[1])) {
            out_b = b1;
            cur = ac_strip_reshape_cont(cur->src[0]);
        } else if (const ggml_tensor* b0 = ac_extract_1d_leaf(cur->src[0])) {
            out_b = b0;
            cur = ac_strip_reshape_cont(cur->src[1]);
        }
    }
    cur = ac_strip_views(cur, true);
    if (!cur) return false;
    if (cur->op == GGML_OP_MUL_MAT && cur->src[0] && cur->src[1]) {
        const ggml_tensor* s0 = ac_strip_views(cur->src[0], true);
        const ggml_tensor* s1 = ac_strip_views(cur->src[1], true);
        const ggml_tensor* im2 = nullptr;
        const ggml_tensor* wc = nullptr;
        if (s0 && s0->op == GGML_OP_IM2COL && s0->src[0] && s0->src[1]) {
            im2 = s0;
            wc = unwrap_weight(s1);
        } else if (s1 && s1->op == GGML_OP_IM2COL && s1->src[0] && s1->src[1]) {
            im2 = s1;
            wc = unwrap_weight(s0);
        }
        if (im2 && wc) {
            const ggml_tensor* w = unwrap_weight(im2->src[0]);
            if (!ac_is_leaf(w) || w != wc) return false;
            out_w = w;
            out_x = im2->src[1];
            out_k = static_cast<uint32_t>(w->ne[0]);
            return true;
        }
        // Per-tap 1x1 conv lowered to MUL_MAT directly
        const ggml_tensor* w0 = unwrap_weight(s0);
        if (ac_is_leaf(w0)) {
            out_w = w0;
            out_x = cur->src[1];
            out_k = 1;
            return true;
        }
    }
    // Check batched CONCAT of per-batch Conv1d (batch > 1 in Conv1dModule!)
    if (cur->op == GGML_OP_CONCAT && cur->src[0] && cur->src[1]) {
        const ggml_tensor* x0 = nullptr;
        const ggml_tensor* w0 = nullptr;
        const ggml_tensor* b0 = nullptr;
        uint32_t k0 = 1;
        if (ac_match_conv1d(cur->src[0], x0, w0, b0, k0)) {
            out_w = w0;
            out_x = ac_strip_views(x0, false);
            out_k = k0;
            if (!out_b) out_b = b0;
            return true;
        }
    }
    return false;
}

bool ac_match_ada_rmsnorm(const ggml_tensor* node, const ggml_tensor*& out_x,
                          const ggml_tensor*& out_emb, MatchedAdaRmsNorm& out) noexcept {
    out_x = out_emb = nullptr;
    if (!node) return false;
    const ggml_tensor* add = ac_strip_reshape_cont(node);
    if (!add || add->op != GGML_OP_ADD || !add->src[0] || !add->src[1]) return false;
    const ggml_tensor* mul = ac_strip_reshape_cont(add->src[0]);
    const ggml_tensor* bias_rep = add->src[1];
    if (!mul || mul->op != GGML_OP_MUL) {
        mul = ac_strip_reshape_cont(add->src[1]);
        bias_rep = add->src[0];
    }
    if (!mul || mul->op != GGML_OP_MUL || !mul->src[0] || !mul->src[1]) return false;

    auto trace_mod = [](const ggml_tensor* t, const ggml_tensor*& emb,
                        const ggml_tensor*& mw, const ggml_tensor*& mb) -> bool {
        const ggml_tensor* u = t;
        if (u && u->op == GGML_OP_REPEAT && u->src[0]) u = u->src[0];
        u = ac_strip_views(u, true);
        return ac_match_linear(u, emb, mw, mb);
    };
    const ggml_tensor* emb_b = nullptr;
    const ggml_tensor* mw_b = nullptr;
    const ggml_tensor* mb_b = nullptr;
    if (!trace_mod(bias_rep, emb_b, mw_b, mb_b)) return false;

    const ggml_tensor* emb_w = nullptr;
    const ggml_tensor* mw_w = nullptr;
    const ggml_tensor* mb_w = nullptr;
    const ggml_tensor* normed = nullptr;
    if (trace_mod(mul->src[1], emb_w, mw_w, mb_w)) {
        normed = mul->src[0];
    } else if (trace_mod(mul->src[0], emb_w, mw_w, mb_w)) {
        normed = mul->src[1];
    } else {
        return false;
    }
    if (mw_w != mw_b || ac_strip_reshape_cont(emb_w) != ac_strip_reshape_cont(emb_b)) return false;

    const ggml_tensor* nb_unused = nullptr;
    bool is_ln = false;
    if (!ac_match_norm(normed, out_x, out.norm_w, nb_unused, out.eps, is_ln) || is_ln) return false;
    out.mod_w = mw_w;
    out.mod_b = mb_w;
    out_emb = ac_strip_reshape_cont(emb_w);
    return true;
}

bool ac_match_timestep_emb(const ggml_tensor* node, const ggml_tensor*& out_t,
                           const ggml_tensor*& out_freqs, const ggml_tensor*& out_w0,
                           const ggml_tensor*& out_b0, const ggml_tensor*& out_w2,
                           const ggml_tensor*& out_b2) noexcept {
    const ggml_tensor* silu_out = nullptr;
    if (!ac_match_linear(node, silu_out, out_w2, out_b2)) return false;
    const ggml_tensor* l0_out = nullptr;
    if (!ac_match_unary(silu_out, GGML_UNARY_OP_SILU, l0_out)) return false;
    const ggml_tensor* cat_in = nullptr;
    if (!ac_match_linear(l0_out, cat_in, out_w0, out_b0)) return false;
    const ggml_tensor* cat = ac_strip_views(cat_in, true);
    if (!cat || cat->op != GGML_OP_CONCAT || !cat->src[0] || !cat->src[1]) return false;
    const ggml_tensor* c0 = ac_strip_views(cat->src[0], true);
    if (!c0 || (c0->op != GGML_OP_COS && c0->op != GGML_OP_SIN) || !c0->src[0]) return false;
    const ggml_tensor* sc = ac_strip_views(c0->src[0], true);
    if (sc && sc->op == GGML_OP_SCALE && sc->src[0]) sc = ac_strip_views(sc->src[0], true);
    if (!sc || sc->op != GGML_OP_MUL || !sc->src[0] || !sc->src[1]) return false;
    const ggml_tensor* a = ac_extract_1d_leaf(sc->src[0]);
    const ggml_tensor* b = ac_extract_1d_leaf(sc->src[1]);
    if (!a || !b) return false;
    if (ggml_nelements(a) < ggml_nelements(b)) {
        out_t = a;
        out_freqs = b;
    } else {
        out_t = b;
        out_freqs = a;
    }
    return true;
}

bool match_audio_dit_cfm_graph(const ggml_cgraph* cgraph, MatchedAudioDitCfmGraph& out) {
    out = MatchedAudioDitCfmGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 800 || n_nodes > 3000) return false;
    auto dbg = [&](const char*, const ggml_tensor* = nullptr) -> bool { return false; };

    const ggml_tensor* last = ggml_graph_node(cg, n_nodes - 1);
    if (!last || last->type != GGML_TYPE_F32 || last->ne[3] != 1) return dbg("last_type", last);
    out.output_bct = last;
    out.T = static_cast<uint32_t>(last->ne[0]);
    out.mel_dim = static_cast<uint32_t>(last->ne[1]);
    out.B = static_cast<uint32_t>(last->ne[2]);
    if (out.B == 0 || out.B > 4u || out.T < 4u || out.mel_dim == 0 || (out.mel_dim % 16u) != 0) {
        return dbg("dims", last);
    }

    // 1. conv2 (1x1 Conv1d: H -> mel_dim)
    const ggml_tensor* pre_conv2 = nullptr;
    uint32_t c2_k = 0;
    if (!ac_match_conv1d(last, pre_conv2, out.conv2_w, out.conv2_b, c2_k) || c2_k != 1u) return dbg("conv2", last);
    const ggml_tensor* final_out = ac_strip_views(pre_conv2, true);

    // 2. cfm_final_layer: Linear(final_lin) <- ADD(MUL(NORM(hidden), add_one(scale)), shift)
    const ggml_tensor* fl_mod = nullptr;
    if (!ac_match_linear(final_out, fl_mod, out.final_lin_w, out.final_lin_b)) return dbg("final_lin", final_out);
    out.H = static_cast<uint32_t>(out.final_lin_w->ne[0]);
    if (out.H < 128u || (out.H % 16u) != 0) return dbg("H_align", out.final_lin_w);

    fl_mod = ac_strip_reshape_cont(fl_mod);
    if (!fl_mod || fl_mod->op != GGML_OP_ADD || !fl_mod->src[0] || !fl_mod->src[1]) return dbg("fl_add", fl_mod);
    const ggml_tensor* fl_mul = ac_strip_reshape_cont(fl_mod->src[0]);
    const ggml_tensor* fl_shift = fl_mod->src[1];
    if (!fl_mul || fl_mul->op != GGML_OP_MUL) {
        fl_mul = ac_strip_reshape_cont(fl_mod->src[1]);
        fl_shift = fl_mod->src[0];
    }
    if (!fl_mul || fl_mul->op != GGML_OP_MUL || !fl_mul->src[0] || !fl_mul->src[1]) return dbg("fl_mul", fl_mul);

    // Trace shift back to final_modulation(SiLU(t1))
    const ggml_tensor* fl_silu = nullptr;
    {
        const ggml_tensor* sh_u = (fl_shift->op == GGML_OP_REPEAT && fl_shift->src[0]) ? fl_shift->src[0] : fl_shift;
        sh_u = ac_strip_views(sh_u, true);
        if (!ac_match_linear(sh_u, fl_silu, out.final_mod_w, out.final_mod_b)) return dbg("fl_mod_lin", sh_u);
    }
    const ggml_tensor* t1_node = nullptr;
    if (!ac_match_unary(fl_silu, GGML_UNARY_OP_SILU, t1_node)) return dbg("fl_silu", fl_silu);
    t1_node = ac_strip_reshape_cont(t1_node);
    if (!ac_match_timestep_emb(t1_node, out.timestep_b, out.t1_freqs, out.t1_w0, out.t1_b0, out.t1_w2, out.t1_b2)) {
        return dbg("t1_emb", t1_node);
    }

    const ggml_tensor* fl_norm = ac_strip_reshape_cont(fl_mul->src[0]);
    if (!fl_norm || fl_norm->op != GGML_OP_NORM) fl_norm = ac_strip_reshape_cont(fl_mul->src[1]);
    if (!fl_norm || fl_norm->op != GGML_OP_NORM || !fl_norm->src[0]) return dbg("fl_norm", fl_norm);
    out.final_ln_eps = ac_op_f32(fl_norm, 0);

    // 3. ADD(wavenet_out, Linear(res_projection, hidden_post_skip))
    const ggml_tensor* post_wn_add = ac_strip_reshape_cont(fl_norm->src[0]);
    if (!post_wn_add || post_wn_add->op != GGML_OP_ADD || !post_wn_add->src[0] || !post_wn_add->src[1]) return dbg("post_wn_add", post_wn_add);
    const ggml_tensor* hidden_post_skip = nullptr;
    const ggml_tensor* wn_out = nullptr;
    if (ac_match_linear(post_wn_add->src[1], hidden_post_skip, out.res_proj_w, out.res_proj_b)) {
        wn_out = ac_strip_views(post_wn_add->src[0], true);
    } else if (ac_match_linear(post_wn_add->src[0], hidden_post_skip, out.res_proj_w, out.res_proj_b)) {
        wn_out = ac_strip_views(post_wn_add->src[1], true);
    } else {
        return dbg("res_proj", post_wn_add);
    }

    // 4. Walk 8L WaveNet backward from wn_out (sum of skip outputs)
    std::vector<MatchedWaveNetLayer> rev_wn;
    const ggml_tensor* wn_acc = wn_out;
    const ggml_tensor* wn_x_in_expected = nullptr;
    const ggml_tensor* t2_node = nullptr;
    while (wn_acc && wn_acc->op == GGML_OP_ADD && wn_acc->src[0] && wn_acc->src[1]) {
        const ggml_tensor* skip_term = wn_acc->src[1];
        const ggml_tensor* prev_acc = wn_acc->src[0];
        const ggml_tensor* acts_in = nullptr;
        MatchedWaveNetLayer wl;
        uint32_t rk = 0;
        if (!ac_match_conv1d(ac_strip_views(skip_term, true), acts_in, wl.res_skip_w, wl.res_skip_b, rk) || rk != 1u) {
            break;
        }
        // acts_in = MUL(TANH(slice0(acts)), SIGMOID(slice1(acts)))
        const ggml_tensor* mul_a = ac_strip_views(acts_in, true);
        if (!mul_a || mul_a->op != GGML_OP_MUL || !mul_a->src[0] || !mul_a->src[1]) return false;
        const ggml_tensor* tanh_in = nullptr;
        if (!ac_match_unary(mul_a->src[0], GGML_UNARY_OP_TANH, tanh_in)) {
            if (!ac_match_unary(mul_a->src[1], GGML_UNARY_OP_TANH, tanh_in)) return false;
        }
        const ggml_tensor* add_g = ac_strip_views(tanh_in, true);
        if (!add_g || add_g->op != GGML_OP_ADD || !add_g->src[0] || !add_g->src[1]) return false;

        // One side of add_g is Conv1d(in_layer, ReflectPad1d(x)), other side is g_l from wavenet_cond(t2)
        const ggml_tensor* padded_x = nullptr;
        const ggml_tensor* g_side = nullptr;
        uint32_t ik = 0;
        if (ac_match_conv1d(add_g->src[0], padded_x, wl.in_w, wl.in_b, ik) && ik > 1u) {
            g_side = add_g->src[1];
        } else if (ac_match_conv1d(add_g->src[1], padded_x, wl.in_w, wl.in_b, ik) && ik > 1u) {
            g_side = add_g->src[0];
        } else {
            return false;
        }
        wl.kernel_size = ik;
        wl.pad = (ik - 1u) / 2u;
        if (!out.wn_cond_w) {
            const ggml_tensor* gu = (g_side->op == GGML_OP_REPEAT && g_side->src[0]) ? g_side->src[0] : g_side;
            const ggml_tensor* t2_raw = nullptr;
            uint32_t gk = 0;
            if (!ac_match_conv1d(ac_strip_views(gu, true), t2_raw, out.wn_cond_w, out.wn_cond_b, gk)) {
                return false;
            }
            t2_node = ac_strip_views(t2_raw, true);
        }
        const ggml_tensor* pad_n = ac_strip_views(padded_x, true);
        if (!pad_n || pad_n->op != GGML_OP_PAD_REFLECT_1D || !pad_n->src[0]) return false;
        wn_x_in_expected = ac_strip_views(pad_n->src[0], true);
        rev_wn.push_back(wl);
        wn_acc = ac_strip_reshape_cont(prev_acc);
    }
    if (rev_wn.empty() || !t2_node) return false;
    out.wn_layers.assign(rev_wn.rbegin(), rev_wn.rend());

    const ggml_tensor* t2_ts = nullptr;
    if (!ac_match_timestep_emb(t2_node, t2_ts, out.t2_freqs, out.t2_w0, out.t2_b0, out.t2_w2, out.t2_b2)) {
        return false;
    }
    if (t2_ts != out.timestep_b) return false;

    // Match conv1(hidden_post_skip)
    {
        const ggml_tensor* c1_x = nullptr;
        if (!ac_match_linear(wn_x_in_expected, c1_x, out.conv1_w, out.conv1_b)) return false;
        if (ac_strip_reshape_cont(c1_x) != ac_strip_reshape_cont(hidden_post_skip)) return false;
    }

    // 5. skip_linear(Concat(dit_norm_out, x_T))
    const ggml_tensor* sl_in = nullptr;
    if (!ac_match_linear(hidden_post_skip, sl_in, out.skip_linear_w, out.skip_linear_b)) return false;
    const ggml_tensor* sl_cat = ac_strip_views(sl_in, true);
    if (!sl_cat || sl_cat->op != GGML_OP_CONCAT || !sl_cat->src[0] || !sl_cat->src[1]) return false;
    const ggml_tensor* dit_norm_out = sl_cat->src[0];
    out.x_bct = ac_strip_views(sl_cat->src[1], true);
    if (!ac_is_leaf(out.x_bct)) return false;

    // 6. dit_norm = AdaRMSNorm(dit_out, t1)
    const ggml_tensor* dit_cur = nullptr;
    const ggml_tensor* dit_norm_emb = nullptr;
    if (!ac_match_ada_rmsnorm(dit_norm_out, dit_cur, dit_norm_emb, out.dit_norm)) return false;
    if (dit_norm_emb != t1_node) return false;

    // 7. Walk 13 DiT layers backward
    std::vector<MatchedDitLayer> rev_dit;
    std::vector<const ggml_tensor*> rev_layer_outs;
    while (dit_cur) {
        const ggml_tensor* add2 = ac_strip_reshape_cont(dit_cur);
        if (!add2 || add2->op != GGML_OP_ADD || !add2->src[0] || !add2->src[1]) break;

        MatchedDitLayer dl;
        // FFN branch: Linear(w2) <- MUL(SILU(Linear(w1)), Linear(w3)) <- AdaRMSNorm(h, t1)
        auto match_dit_ffn = [&](const ggml_tensor* br, const ggml_tensor* exp_h) -> bool {
            const ggml_tensor* mul = nullptr;
            const ggml_tensor* b_unused = nullptr;
            if (!ac_match_linear(br, mul, dl.ffn_w2, b_unused)) return false;
            mul = ac_strip_reshape_cont(mul);
            if (!mul || mul->op != GGML_OP_MUL || !mul->src[0] || !mul->src[1]) return false;
            const ggml_tensor* g_lin = nullptr;
            const ggml_tensor* u_lin = nullptr;
            if (ac_match_unary(mul->src[0], GGML_UNARY_OP_SILU, g_lin)) u_lin = mul->src[1];
            else if (ac_match_unary(mul->src[1], GGML_UNARY_OP_SILU, g_lin)) u_lin = mul->src[0];
            else return false;
            const ggml_tensor* gx = nullptr;
            const ggml_tensor* ux = nullptr;
            if (!ac_match_linear(g_lin, gx, dl.ffn_w1, b_unused)) return false;
            if (!ac_match_linear(u_lin, ux, dl.ffn_w3, b_unused)) return false;
            if (ac_strip_reshape_cont(gx) != ac_strip_reshape_cont(ux)) return false;
            dl.ffn_size = static_cast<uint32_t>(dl.ffn_w1->ne[1]);
            const ggml_tensor* h_in = nullptr;
            const ggml_tensor* emb = nullptr;
            if (!ac_match_ada_rmsnorm(gx, h_in, emb, dl.ffn_norm)) return false;
            return emb == t1_node && ac_strip_reshape_cont(h_in) == ac_strip_reshape_cont(exp_h);
        };

        const ggml_tensor* post_attn = nullptr;
        if (match_dit_ffn(add2->src[1], add2->src[0])) post_attn = add2->src[0];
        else if (match_dit_ffn(add2->src[0], add2->src[1])) post_attn = add2->src[1];
        else break;

        // Attn branch: ADD(x, O(FLASH_ATTN_EXT(RoPE(Q), RoPE(K), V)))
        const ggml_tensor* add1 = ac_strip_reshape_cont(post_attn);
        if (!add1 || add1->op != GGML_OP_ADD || !add1->src[0] || !add1->src[1]) return false;

        auto match_dit_attn = [&](const ggml_tensor* br, const ggml_tensor* exp_x) -> bool {
            const ggml_tensor* ctx_in = nullptr;
            const ggml_tensor* b_unused = nullptr;
            if (!ac_match_linear(br, ctx_in, dl.o_w, b_unused)) return false;
            const ggml_tensor* fa = ac_strip_views(ctx_in, true);
            if (!fa || fa->op != GGML_OP_FLASH_ATTN_EXT || !fa->src[0] || !fa->src[1] || !fa->src[2]) return false;
            dl.attn_scale = ac_op_f32(fa, 0);
            const uint32_t hd = static_cast<uint32_t>(fa->src[0]->ne[0]);
            const uint32_t nh = static_cast<uint32_t>(fa->src[0]->ne[2]);
            if (out.n_heads == 0) {
                out.n_heads = nh;
                out.head_dim = hd;
            } else if (out.n_heads != nh || out.head_dim != hd) {
                return false;
            }
            const ggml_tensor* qr = ac_strip_views(fa->src[0], true);
            const ggml_tensor* kr = ac_strip_views(fa->src[1], true);
            const ggml_tensor* vr = ac_strip_views(fa->src[2], true);
            if (!qr || qr->op != GGML_OP_ROPE || !kr || kr->op != GGML_OP_ROPE) return false;
            dl.rope.n_dims = ac_op_i32(qr, 1);
            dl.rope.mode = ac_op_i32(qr, 2);
            dl.rope.no_trunc = ac_op_i32(qr, 3);
            dl.rope.n_ctx_orig = ac_op_i32(qr, 4);
            dl.rope.freq_base = ac_op_f32(qr, 5);
            dl.rope.freq_scale = ac_op_f32(qr, 6);
            dl.rope.ext_factor = ac_op_f32(qr, 7);
            dl.rope.attn_factor = ac_op_f32(qr, 8);
            dl.rope.beta_fast = ac_op_f32(qr, 9);
            dl.rope.beta_slow = ac_op_f32(qr, 10);
            if (!out.positions) out.positions = qr->src[1];
            else if (out.positions != qr->src[1]) return false;

            const ggml_tensor* qkv_q = ac_strip_views(qr->src[0], true);
            const ggml_tensor* qkv_k = ac_strip_views(kr->src[0], true);
            const ggml_tensor* qkv_v = ac_strip_views(vr, true);
            if (!qkv_q || qkv_q != qkv_k || qkv_q != qkv_v) return false;
            const ggml_tensor* an_out = nullptr;
            if (!ac_match_linear(qkv_q, an_out, dl.qkv_w, b_unused)) return false;
            const ggml_tensor* x_in = nullptr;
            const ggml_tensor* emb = nullptr;
            if (!ac_match_ada_rmsnorm(an_out, x_in, emb, dl.attn_norm)) return false;
            return emb == t1_node && ac_strip_reshape_cont(x_in) == ac_strip_reshape_cont(exp_x);
        };

        const ggml_tensor* x_pre = nullptr;
        if (match_dit_attn(add1->src[1], add1->src[0])) x_pre = add1->src[0];
        else if (match_dit_attn(add1->src[0], add1->src[1])) x_pre = add1->src[1];
        else return false;

        // Optional U-Net skip_in: Linear(Concat(x_prev, skip_tensor))
        const ggml_tensor* x_next = ac_strip_reshape_cont(x_pre);
        {
            const ggml_tensor* sk_in = nullptr;
            const ggml_tensor* sk_w = nullptr;
            const ggml_tensor* sk_b = nullptr;
            if (ac_match_linear(x_next, sk_in, sk_w, sk_b) &&
                sk_w->ne[0] == static_cast<int64_t>(2u * out.H) &&
                sk_w->ne[1] == static_cast<int64_t>(out.H)) {
                const ggml_tensor* sk_cat = ac_strip_views(sk_in, true);
                if (sk_cat && sk_cat->op == GGML_OP_CONCAT && sk_cat->src[0] && sk_cat->src[1]) {
                    dl.skip_w = sk_w;
                    dl.skip_b = sk_b;
                    dl.skip_src = ac_strip_reshape_cont(sk_cat->src[1]);
                    x_next = ac_strip_reshape_cont(sk_cat->src[0]);
                }
            }
        }

        rev_layer_outs.push_back(ac_strip_reshape_cont(dit_cur));
        rev_dit.push_back(dl);
        dit_cur = x_next;
    }

    if (rev_dit.size() < 4u) return false;
    out.dit_layers.assign(rev_dit.rbegin(), rev_dit.rend());
    std::vector<const ggml_tensor*> layer_outs(rev_layer_outs.rbegin(), rev_layer_outs.rend());
    out.skip_from_layer.assign(out.dit_layers.size(), -1);
    for (size_t i = 0; i < out.dit_layers.size(); ++i) {
        if (out.dit_layers[i].skip_src) {
            int found = -1;
            for (size_t j = 0; j < i; ++j) {
                if (layer_outs[j] == out.dit_layers[i].skip_src) {
                    found = static_cast<int>(j);
                    break;
                }
            }
            if (found < 0) return false;
            out.skip_from_layer[i] = found;
        }
    }

    // 8. cond_x_merge(Concat(Concat(Concat(x_T, prompt_T), cond_proj(cond_btc)), bcast(style_bc)))
    const ggml_tensor* m_in = nullptr;
    if (!ac_match_linear(dit_cur, m_in, out.cond_x_merge_w, out.cond_x_merge_b)) return false;
    const ggml_tensor* cat3 = ac_strip_views(m_in, true);
    if (!cat3 || cat3->op != GGML_OP_CONCAT || !cat3->src[0] || !cat3->src[1]) return false;
    out.style_bc = ac_extract_1d_leaf(cat3->src[1]);
    if (!out.style_bc) return false;
    out.style_dim = static_cast<uint32_t>(out.style_bc->ne[0]);

    const ggml_tensor* cat2 = ac_strip_views(cat3->src[0], true);
    if (!cat2 || cat2->op != GGML_OP_CONCAT || !cat2->src[0] || !cat2->src[1]) return false;
    if (!ac_match_linear(cat2->src[1], out.cond_btc, out.cond_proj_w, out.cond_proj_b)) return false;
    out.cond_btc = ac_strip_views(out.cond_btc, true);
    if (!ac_is_leaf(out.cond_btc)) return false;

    const ggml_tensor* cat1 = ac_strip_views(cat2->src[0], true);
    if (!cat1 || cat1->op != GGML_OP_CONCAT || !cat1->src[0] || !cat1->src[1]) return false;
    if (ac_strip_views(cat1->src[0], true) != out.x_bct) return false;
    out.prompt_bct = ac_strip_views(cat1->src[1], true);
    if (!ac_is_leaf(out.prompt_bct)) return false;

    uint64_t h = 0x44495443464D3031ULL;
    h = mix_hash(h, (static_cast<uint64_t>(out.B) << 32) | out.T);
    h = mix_hash(h, (static_cast<uint64_t>(out.H) << 32) | (static_cast<uint64_t>(out.mel_dim) << 16) | out.style_dim);
    h = mix_hash(h, (static_cast<uint64_t>(out.dit_layers.size()) << 32) | out.wn_layers.size());
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.cond_x_merge_w->data));
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.final_lin_w->data));
    out.hash = h;
    return true;
}

// Small host helpers for timestep MLP & per-batch modulation vectors (B=2, < 0.15 ms total)
void host_mod_linear(const float* in_bm, uint32_t B, const AudioDitCfmPlan::ModLin& m, float* out_bm) {
    for (uint32_t b = 0; b < B; ++b) {
        const float* x = in_bm + static_cast<size_t>(b) * m.in_d;
        float* y = out_bm + static_cast<size_t>(b) * m.out_d;
        for (uint32_t o = 0; o < m.out_d; ++o) {
            const float* wr = m.w.data() + static_cast<size_t>(o) * m.in_d;
            double acc = m.b.empty() ? 0.0 : static_cast<double>(m.b[o]);
            for (uint32_t i = 0; i < m.in_d; ++i) acc += static_cast<double>(x[i]) * static_cast<double>(wr[i]);
            y[o] = static_cast<float>(acc);
        }
    }
}

void host_timestep_emb(const float* ts_b, uint32_t B, const std::vector<float>& freqs,
                       const std::vector<float>& w0, const std::vector<float>& b0,
                       const std::vector<float>& w2, const std::vector<float>& b2,
                       uint32_t H, std::vector<float>& out_bh) {
    const uint32_t F = static_cast<uint32_t>(freqs.size());
    std::vector<float> sincos(static_cast<size_t>(B) * 2u * F);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < F; ++i) {
            const float a = ts_b[b] * freqs[i] * 1000.0f;
            sincos[static_cast<size_t>(b) * 2u * F + i] = std::cos(a);
            sincos[static_cast<size_t>(b) * 2u * F + F + i] = std::sin(a);
        }
    }
    std::vector<float> mid(static_cast<size_t>(B) * H);
    AudioDitCfmPlan::ModLin m0{w0, b0, 2u * F, H};
    AudioDitCfmPlan::ModLin m2{w2, b2, H, H};
    host_mod_linear(sincos.data(), B, m0, mid.data());
    for (float& v : mid) v = v / (1.0f + std::exp(-v));
    out_bh.resize(static_cast<size_t>(B) * H);
    host_mod_linear(mid.data(), B, m2, out_bh.data());
}

// Emit 1/2/4-core 2D BF16 block copy: dst[0..rows, dst_col_off..+cols] = src[0..rows, src_col_off..+cols]
void emit_copy_2d_bf16_4core(MultiCoreCmdBuffer& cmd, uint32_t rows, uint32_t cols,
                             uint8_t src_tag, uint64_t src_base, uint32_t src_stride, uint32_t src_col_off,
                             uint8_t dst_tag, uint64_t dst_base, uint32_t dst_stride, uint32_t dst_col_off,
                             uint16_t barrier_msg_id) {
    const uint32_t nc = cmd.num_cores();
    const uint32_t tm_max = std::min<uint32_t>(rows, 64u);
    const uint32_t tn_max = std::min<uint32_t>(cols, 128u);
    auto make_s2l = [](uint32_t c, uint32_t w, uint32_t stride, uint8_t tag, uint64_t off) {
        const uint32_t c_str = ((w + 31u) / 32u) * 32u;
        DmaTensorDesc d;
        d.stride_enable = 1;
        d.src_data_format = DmaFormat::Bf16;
        d.src_nsize = 1;
        d.src_csize = static_cast<uint16_t>(c);
        d.src_hsize = 1;
        d.src_wsize = static_cast<uint16_t>(w);
        d.src_nstride = c * stride;
        d.src_cstride = stride;
        d.src_hstride = w;
        d.src_wstride = 1;
        d.dst_nsize = 1;
        d.dst_csize = static_cast<uint16_t>(c);
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(w);
        d.dst_nstride = ((c + 63u) / 64u) * c_str;
        d.dst_cstride = c_str;
        d.dst_hstride = w;
        d.dst_wstride = 1;
        d.src_addr = make_tagged_addr(tag, off);
        d.dst_addr = make_lmem_dma_addr(0u);
        return d;
    };
    auto make_l2s = [](uint32_t c, uint32_t w, uint32_t stride, uint8_t tag, uint64_t off) {
        const uint32_t c_str = ((w + 31u) / 32u) * 32u;
        DmaTensorDesc d;
        d.stride_enable = 1;
        d.src_data_format = DmaFormat::Bf16;
        d.src_nsize = 1;
        d.src_csize = static_cast<uint16_t>(c);
        d.src_hsize = 1;
        d.src_wsize = static_cast<uint16_t>(w);
        d.src_nstride = ((c + 63u) / 64u) * c_str;
        d.src_cstride = c_str;
        d.src_hstride = w;
        d.src_wstride = 1;
        d.dst_nsize = 1;
        d.dst_csize = static_cast<uint16_t>(c);
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(w);
        d.dst_nstride = c * stride;
        d.dst_cstride = stride;
        d.dst_hstride = w;
        d.dst_wstride = 1;
        d.src_addr = make_lmem_dma_addr(0u);
        d.dst_addr = make_tagged_addr(tag, off);
        return d;
    };
    for (uint32_t c = 0; c < nc; ++c) {
        const uint32_t r0 = (rows * c) / nc;
        const uint32_t r1 = (rows * (c + 1u)) / nc;
        if (r0 >= r1) continue;
        auto& st = cmd.core(c);
        for (uint32_t r = r0; r < r1; r += tm_max) {
            const uint32_t cr = std::min(tm_max, r1 - r);
            for (uint32_t col = 0; col < cols; col += tn_max) {
                const uint32_t cc = std::min(tn_max, cols - col);
                const uint64_t s_off = src_base + (static_cast<uint64_t>(r) * src_stride + src_col_off + col) * 2ULL;
                const uint64_t d_off = dst_base + (static_cast<uint64_t>(r) * dst_stride + dst_col_off + col) * 2ULL;
                st.emit_dma_tensor(make_s2l(cr, cc, src_stride, src_tag, s_off));
                st.emit_dma_tensor(make_l2s(cr, cc, dst_stride, dst_tag, d_off));
            }
        }
    }
    cmd.emit_all_cores_barrier(barrier_msg_id);
}

bool try_execute_audio_dit_cfm(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    MatchedAudioDitCfmGraph g;
    if (!match_audio_dit_cfm_graph(cgraph, g)) return false;

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;

    ggml_backend_buffer_t w_ggml_buf = g.cond_x_merge_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return false;

    auto check_w = [&](const ggml_tensor* t) { return !t || t->buffer == w_ggml_buf; };
    if (!check_w(g.cond_proj_w) || !check_w(g.cond_x_merge_w) || !check_w(g.skip_linear_w) ||
        !check_w(g.conv1_w) || !check_w(g.res_proj_w) || !check_w(g.final_lin_w)) {
        return false;
    }
    for (const auto& dl : g.dit_layers) {
        if (!check_w(dl.skip_w) || !check_w(dl.qkv_w) || !check_w(dl.o_w) ||
            !check_w(dl.ffn_w1) || !check_w(dl.ffn_w3) || !check_w(dl.ffn_w2)) {
            return false;
        }
    }

    const uint32_t B = g.B;
    const uint32_t T = g.T;
    const uint32_t M_bt = B * T;
    const uint32_t H = g.H;
    const uint32_t mel_dim = g.mel_dim;
    const uint32_t mel_pad = align_up_u32(mel_dim, 16u);
    const uint32_t merge_in_dim = static_cast<uint32_t>(g.cond_x_merge_w->ne[0]);
    const bool mmap = ctx.opt_mmap_ion;

    auto& cs = get_conformer_state(ctx);
    const uint64_t pkey = mix_hash(g.hash, wbuf->base_addr) ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);
    auto pit = cs.audio_dit_plans.find(pkey);
    if (pit == cs.audio_dit_plans.end()) {
        if (cs.audio_dit_plans.size() >= ConformerBackendState::kMaxEncPlans && !cs.audio_dit_lru.empty()) {
            rt->sync_if_inflight();
            cs.audio_dit_plans.erase(cs.audio_dit_lru.front());
            cs.audio_dit_lru.pop_front();
        }

        AudioDitCfmPlan plan;
        plan.hash = g.hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.B = B;
        plan.T = T;
        plan.H = H;
        plan.mel_dim = mel_dim;
        plan.mel_pad = mel_pad;
        plan.merge_in_dim = merge_in_dim;
        plan.head_dim = g.head_dim;
        build_rope_freq_table(g.dit_layers[0].rope, nullptr, g.head_dim, plan.rope_table);

        // Cache tiny host weights for timestep MLPs & AdaRMSNorm/WaveNet modulations
        auto load_mod = [&](const ggml_tensor* w, const ggml_tensor* b) {
            AudioDitCfmPlan::ModLin m;
            m.w = fetch_tensor_as_f32_flat(w);
            if (b) m.b = fetch_tensor_as_f32_flat(b);
            m.in_d = static_cast<uint32_t>(w->ne[0]);
            m.out_d = static_cast<uint32_t>(w->ne[1]);
            if (w->ne[0] == 1 && w->ne[1] > 1 && w->ne[2] > 1) {
                // Conv1d 1x1 weight [1, C_in, C_out]
                m.in_d = static_cast<uint32_t>(w->ne[1]);
                m.out_d = static_cast<uint32_t>(w->ne[2]);
            }
            return m;
        };
        plan.t1_freqs = fetch_tensor_as_f32_flat(g.t1_freqs);
        plan.t1_w0 = fetch_tensor_as_f32_flat(g.t1_w0);
        plan.t1_b0 = fetch_tensor_as_f32_flat(g.t1_b0);
        plan.t1_w2 = fetch_tensor_as_f32_flat(g.t1_w2);
        plan.t1_b2 = fetch_tensor_as_f32_flat(g.t1_b2);
        plan.t2_freqs = fetch_tensor_as_f32_flat(g.t2_freqs);
        plan.t2_w0 = fetch_tensor_as_f32_flat(g.t2_w0);
        plan.t2_b0 = fetch_tensor_as_f32_flat(g.t2_b0);
        plan.t2_w2 = fetch_tensor_as_f32_flat(g.t2_w2);
        plan.t2_b2 = fetch_tensor_as_f32_flat(g.t2_b2);
        plan.dit_attn_mod.reserve(g.dit_layers.size());
        plan.dit_ffn_mod.reserve(g.dit_layers.size());
        for (const auto& dl : g.dit_layers) {
            plan.dit_attn_mod.push_back(load_mod(dl.attn_norm.mod_w, dl.attn_norm.mod_b));
            plan.dit_ffn_mod.push_back(load_mod(dl.ffn_norm.mod_w, dl.ffn_norm.mod_b));
        }
        plan.dit_out_mod = load_mod(g.dit_norm.mod_w, g.dit_norm.mod_b);
        plan.wn_cond_mod = load_mod(g.wn_cond_w, g.wn_cond_b);
        plan.final_mod = load_mod(g.final_mod_w, g.final_mod_b);

        // 1. Build 2D linear weight slab
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.push_back({g.cond_proj_w, 0u});
        wreqs.push_back({g.cond_x_merge_w, 0u});
        for (const auto& dl : g.dit_layers) {
            if (dl.skip_w) wreqs.push_back({dl.skip_w, 0u});
            wreqs.push_back({dl.qkv_w, 0u});
            wreqs.push_back({dl.o_w, 0u});
            wreqs.push_back({dl.ffn_w1, 0u});
            wreqs.push_back({dl.ffn_w3, 0u});
            wreqs.push_back({dl.ffn_w2, 0u});
        }
        wreqs.push_back({g.skip_linear_w, 0u});
        wreqs.push_back({g.conv1_w, 0u});
        wreqs.push_back({g.res_proj_w, 0u});
        wreqs.push_back({g.final_lin_w, 0u});
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return false;
        }

        // 2. Pack biases, norm weights, WaveNet Conv1d weights, and conv2 weight into params_ion
        struct Blob { uint64_t off = 0; std::vector<uint8_t> bytes; };
        std::vector<Blob> blobs;
        uint64_t pcur = 0;
        auto stage_bytes = [&](const void* d, size_t nbytes) -> uint64_t {
            pcur = align_up_sz(static_cast<size_t>(pcur), 256u);
            const uint64_t off = pcur;
            Blob b;
            b.off = off;
            b.bytes.resize(nbytes);
            std::memcpy(b.bytes.data(), d, nbytes);
            blobs.push_back(std::move(b));
            pcur += nbytes;
            return off;
        };
        auto stage_f32 = [&](const ggml_tensor* t, uint32_t pad_to = 0u) -> uint64_t {
            if (!t) return 0ULL;
            auto v = fetch_tensor_as_f32_flat(t);
            if (pad_to > v.size()) v.resize(pad_to, 0.0f);
            return stage_bytes(v.data(), v.size() * sizeof(float));
        };

        const uint64_t off_cond_proj_b = stage_f32(g.cond_proj_b);
        const uint64_t off_merge_b = stage_f32(g.cond_x_merge_b);
        const uint64_t off_skip_lin_b = stage_f32(g.skip_linear_b);
        const uint64_t off_conv1_b = stage_f32(g.conv1_b);
        const uint64_t off_res_proj_b = stage_f32(g.res_proj_b);
        const uint64_t off_final_lin_b = stage_f32(g.final_lin_b);
        const uint64_t off_dit_out_nw = stage_f32(g.dit_norm.norm_w);
        std::vector<float> ones_h(H, 1.0f);
        const uint64_t off_ones_h = stage_bytes(ones_h.data(), ones_h.size() * sizeof(float));

        struct DitOffs { uint64_t skip_b = 0, attn_nw = 0, ffn_nw = 0; };
        std::vector<DitOffs> doffs(g.dit_layers.size());
        for (size_t i = 0; i < g.dit_layers.size(); ++i) {
            doffs[i].skip_b = stage_f32(g.dit_layers[i].skip_b);
            doffs[i].attn_nw = stage_f32(g.dit_layers[i].attn_norm.norm_w);
            doffs[i].ffn_nw = stage_f32(g.dit_layers[i].ffn_norm.norm_w);
        }

        struct WnOffs { uint64_t in_w = 0, in_b = 0, rs_w = 0, rs_b = 0; uint32_t rs_out_c = 0; };
        std::vector<WnOffs> woffs(g.wn_layers.size());
        for (size_t i = 0; i < g.wn_layers.size(); ++i) {
            const auto& wl = g.wn_layers[i];
            auto iw = fetch_tensor_as_f32_flat(wl.in_w);
            auto iw_p = pack_conv1d_weight_f32_to_bf16(iw.data(), wl.kernel_size, H, 2u * H);
            woffs[i].in_w = stage_bytes(iw_p.data(), iw_p.size() * sizeof(uint16_t));
            woffs[i].in_b = stage_f32(wl.in_b);
            const uint32_t rs_oc = (i + 1u < g.wn_layers.size()) ? (2u * H) : H;
            woffs[i].rs_out_c = rs_oc;
            auto rw = fetch_tensor_as_f32_flat(wl.res_skip_w);
            std::vector<uint16_t> rw_bf(rw.size());
            f32_to_bf16_vec(rw.data(), rw_bf.data(), rw.size());
            woffs[i].rs_w = stage_bytes(rw_bf.data(), rw_bf.size() * sizeof(uint16_t));
            woffs[i].rs_b = stage_f32(wl.res_skip_b);
        }
        uint64_t off_conv2_w = 0, off_conv2_b = 0;
        {
            auto c2w = fetch_tensor_as_f32_flat(g.conv2_w);
            std::vector<uint16_t> c2_bf(static_cast<size_t>(mel_pad) * H, 0u);
            f32_to_bf16_vec(c2w.data(), c2_bf.data(), c2w.size());
            off_conv2_w = stage_bytes(c2_bf.data(), c2_bf.size() * sizeof(uint16_t));
            off_conv2_b = stage_f32(g.conv2_b, mel_pad);
        }

        pcur = align_up_sz(static_cast<size_t>(std::max<uint64_t>(pcur, 4096ULL)), 4096u);
        plan.params_ion = rt->alloc_ion(static_cast<size_t>(pcur));
        for (const auto& b : blobs) plan.params_ion.upload(b.bytes.data(), b.bytes.size(), b.off);

        // 3. Plan activation ION scratch
        const auto attn_sp = plan_joint_attention_scratch(T, T, g.n_heads, g.head_dim, false);
        uint32_t max_ffn = 0;
        for (const auto& dl : g.dit_layers) max_ffn = std::max(max_ffn, dl.ffn_size);

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        auto alloc_bytes = [&](uint64_t bytes) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(bytes, 4096ULL)), 4096u);
            return off;
        };

        const uint64_t off_cond_raw = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        const uint64_t off_cond_proj = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        const uint64_t off_in_merge = alloc_bf16(static_cast<uint64_t>(M_bt) * merge_in_dim);
        const uint64_t off_x_btc = alloc_bf16(static_cast<uint64_t>(M_bt) * mel_dim);
        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        const uint64_t off_skip_cat = alloc_bf16(static_cast<uint64_t>(M_bt) * 2u * H);
        const uint64_t off_qkv = alloc_bf16(static_cast<uint64_t>(M_bt) * 3u * H);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        const uint64_t off_k_scr = alloc_bytes(attn_sp.k_scratch_bytes);
        const uint64_t off_v_scr = alloc_bytes(attn_sp.v_scratch_bytes);
        const uint64_t off_gate = alloc_bf16(static_cast<uint64_t>(M_bt) * std::max(max_ffn, 2u * H));
        const uint64_t off_up = alloc_bf16(static_cast<uint64_t>(M_bt) * max_ffn);
        const uint64_t off_wn_pad = alloc_bf16(static_cast<uint64_t>(B) * (T + 4u) * H);
        const uint64_t off_wn_conv = alloc_bf16(static_cast<uint64_t>(M_bt) * 2u * H);
        const uint64_t off_wn_act = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        const uint64_t off_wn_acc = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        const uint64_t off_out_mel = alloc_bf16(static_cast<uint64_t>(M_bt) * mel_pad);

        std::vector<uint64_t> off_skips(g.dit_layers.size(), 0ULL);
        for (size_t i = 0; i < g.dit_layers.size(); ++i) {
            bool needed = false;
            for (int sf : g.skip_from_layer) {
                if (sf == static_cast<int>(i)) needed = true;
            }
            if (needed) off_skips[i] = alloc_bf16(static_cast<uint64_t>(M_bt) * H);
        }

        plan.off_in_merge = off_in_merge;
        plan.off_x_btc = off_x_btc;
        plan.off_out_mel = off_out_mel;
        // Reuse off_cond_raw right after off_in_merge? Wait: upload cond_btc to off_cond_raw
        // Let's pack x_T, prompt_T, style directly into off_in_merge on host, and copy cond_proj into col 2*mel_dim!
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));
        if (mmap) plan.act_ion.map();

        // 4. Plan dyn_ion: RoPE cos/sin + tail mask + per-batch AdaRMSNorm/WaveNet/Final mod vectors
        uint64_t dyn_cur = 0;
        auto alloc_dyn_f32 = [&](size_t n) {
            const uint64_t off = dyn_cur;
            dyn_cur += align_up_sz(n * sizeof(float), 256u);
            return off;
        };
        plan.off_tail_mask = alloc_dyn_f32(attn_sp.b_kv);
        plan.off_rope_cos = alloc_dyn_f32(static_cast<size_t>(T) * (g.head_dim / 2u));
        plan.off_rope_sin = alloc_dyn_f32(static_cast<size_t>(T) * (g.head_dim / 2u));
        plan.off_dit_attn_s.resize(g.dit_layers.size());
        plan.off_dit_attn_b.resize(g.dit_layers.size());
        plan.off_dit_ffn_s.resize(g.dit_layers.size());
        plan.off_dit_ffn_b.resize(g.dit_layers.size());
        for (size_t i = 0; i < g.dit_layers.size(); ++i) {
            plan.off_dit_attn_s[i] = alloc_dyn_f32(static_cast<size_t>(B) * H);
            plan.off_dit_attn_b[i] = alloc_dyn_f32(static_cast<size_t>(B) * H);
            plan.off_dit_ffn_s[i] = alloc_dyn_f32(static_cast<size_t>(B) * H);
            plan.off_dit_ffn_b[i] = alloc_dyn_f32(static_cast<size_t>(B) * H);
        }
        plan.off_dit_out_s = alloc_dyn_f32(static_cast<size_t>(B) * H);
        plan.off_dit_out_b = alloc_dyn_f32(static_cast<size_t>(B) * H);
        plan.off_wn_g.resize(g.wn_layers.size());
        for (size_t i = 0; i < g.wn_layers.size(); ++i) {
            plan.off_wn_g[i] = alloc_dyn_f32(static_cast<size_t>(B) * 2u * H);
        }
        plan.off_final_s = alloc_dyn_f32(static_cast<size_t>(B) * H);
        plan.off_final_b = alloc_dyn_f32(static_cast<size_t>(B) * H);
        dyn_cur = align_up_sz(static_cast<size_t>(dyn_cur), 4096u);
        plan.dyn_ion = rt->alloc_ion(static_cast<size_t>(dyn_cur));
        if (mmap) plan.dyn_ion.map();

        std::vector<float> tmask(attn_sp.b_kv, 0.0f);
        if (attn_sp.s_kv_pad > T) {
            const uint32_t valid_tail = T - (attn_sp.s_kv_pad - attn_sp.b_kv);
            for (uint32_t j = valid_tail; j < attn_sp.b_kv; ++j) tmask[j] = -1e9f;
        }
        plan.dyn_ion.upload(tmask.data(), tmask.size() * sizeof(float), plan.off_tail_mask);

        // 5. Emit entire 13L U-Net DiT + 8L WaveNet + Final Layer + Conv2 into 1-Launch StaticProgram!
        constexpr uint8_t kTagAct = 4u;
        constexpr uint8_t kTagParams = 19u;
        constexpr uint8_t kTagDyn = 10u;
        constexpr uint32_t kMaxChunkCmds = 350000u;
        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());
        auto flush_chunk = [&]() {
            cmd.finalize();
            plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, mmap));
            cmd = MultiCoreCmdBuffer(rt->topology());
            next_msg = 0x18u;
            cmd.emit_all_cores_barrier(take_msg());
        };
        auto check_chunk = [&]() {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxChunkCmds ||
                    cmd.core(c).gdma_cmd_count() >= kMaxChunkCmds) {
                    flush_chunk();
                    break;
                }
            }
        };

        auto emit_dit_lin = [&](uint32_t M_r, uint64_t in_o, uint64_t out_o,
                                const ggml_tensor* w_t, uint64_t b_o, bool has_b) {
            const auto& mat = find_whisper_mat(plan.wslab, wbuf, w_t);
            if (mat.is_dq2) {
                Dq2MatMulConfig mm;
                mm.M = M_r;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.group_size = mat.group_size;
                mm.weight_bits = mat.weight_bits;
                mm.weight_signed = false;
                mm.sym_zp_bf16 = mat.sym_zp_bf16;
                mm.tag_input = kTagAct;
                mm.offset_input = in_o;
                mm.tag_output = kTagAct;
                mm.offset_output = out_o;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.offset_weight_hi = mat.w_hi_offset;
                mm.tag_scale_zp = mat.weight_tag;
                mm.offset_scale_zp = mat.q_offset;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
                if (has_b) {
                    BiasAddConfig ba;
                    ba.M = M_r;
                    ba.N = mat.N_pad;
                    ba.tag_input = kTagAct;
                    ba.offset_input = out_o;
                    ba.tag_bias = kTagParams;
                    ba.offset_bias = b_o;
                    ba.tag_output = kTagAct;
                    ba.offset_output = out_o;
                    ba.emit_end_barrier = true;
                    ba.barrier_msg_id = take_msg();
                    emit_bias_add_4core(cmd, ba);
                }
            } else {
                Bf16MatMulConfig mm;
                mm.M = M_r;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.tag_input = kTagAct;
                mm.offset_input = in_o;
                mm.tag_output = kTagAct;
                mm.offset_output = out_o;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.has_bias = has_b;
                mm.tag_bias = kTagParams;
                mm.offset_bias = b_o;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            }
        };

        auto emit_ada_rms = [&](uint64_t in_o, uint64_t out_o, uint64_t nw_o, float eps,
                                uint64_t dyn_s_o, uint64_t dyn_b_o) {
            RmsNormConfig rn;
            rn.M = M_bt;
            rn.hidden = H;
            rn.eps = eps;
            rn.has_weight = true;
            rn.tag_input = kTagAct;
            rn.offset_input = in_o;
            rn.tag_weight = kTagParams;
            rn.offset_weight = nw_o;
            rn.tag_output = kTagAct;
            rn.offset_output = out_o;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, rn);

            for (uint32_t b = 0; b < B; ++b) {
                ChannelAffineConfig ca;
                ca.M = T;
                ca.N = H;
                ca.has_scale = true;
                ca.has_bias = true;
                ca.tag_in = kTagAct;
                ca.tag_out = kTagAct;
                ca.tag_params = kTagDyn;
                ca.offset_in = out_o + static_cast<uint64_t>(b) * T * H * 2ULL;
                ca.offset_out = ca.offset_in;
                ca.offset_scale = dyn_s_o + static_cast<uint64_t>(b) * H * 4ULL;
                ca.offset_bias = dyn_b_o + static_cast<uint64_t>(b) * H * 4ULL;
                ca.emit_end_barrier = (b + 1u == B);
                ca.barrier_msg_id = take_msg();
                emit_channel_affine_4core(cmd, ca);
            }
        };

        // 5a. cond_projection(cond_btc) -> copy into merge_in[:, 2*mel_dim .. 2*mel_dim+H) -> cond_x_merge
        emit_dit_lin(M_bt, off_cond_raw, off_cond_proj, g.cond_proj_w, off_cond_proj_b, g.cond_proj_b != nullptr);
        emit_copy_2d_bf16_4core(cmd, M_bt, H,
                                kTagAct, off_cond_proj, H, 0u,
                                kTagAct, off_in_merge, merge_in_dim, 2u * mel_dim, take_msg());
        emit_dit_lin(M_bt, off_in_merge, off_hidden, g.cond_x_merge_w, off_merge_b, g.cond_x_merge_b != nullptr);

        // 5b. 13L U-Net DiT layers
        for (size_t il = 0; il < g.dit_layers.size(); ++il) {
            const auto& dl = g.dit_layers[il];
            const auto& dof = doffs[il];

            if (g.skip_from_layer[il] >= 0) {
                const uint64_t sk_off = off_skips[static_cast<size_t>(g.skip_from_layer[il])];
                emit_copy_2d_bf16_4core(cmd, M_bt, H, kTagAct, off_hidden, H, 0u,
                                        kTagAct, off_skip_cat, 2u * H, 0u, take_msg());
                emit_copy_2d_bf16_4core(cmd, M_bt, H, kTagAct, sk_off, H, 0u,
                                        kTagAct, off_skip_cat, 2u * H, H, take_msg());
                emit_dit_lin(M_bt, off_skip_cat, off_hidden, dl.skip_w, dof.skip_b, dl.skip_b != nullptr);
            }

            // Attention
            emit_ada_rms(off_hidden, off_norm, dof.attn_nw, dl.attn_norm.eps,
                         plan.off_dit_attn_s[il], plan.off_dit_attn_b[il]);
            emit_dit_lin(M_bt, off_norm, off_qkv, dl.qkv_w, 0ULL, false);

            for (uint32_t b = 0; b < B; ++b) {
                const uint64_t b_qkv = off_qkv + static_cast<uint64_t>(b) * T * 3u * H * 2ULL;
                const uint64_t b_out = off_attn_out + static_cast<uint64_t>(b) * T * H * 2ULL;
                JointAttentionConfig jac;
                jac.S_q = T;
                jac.S_kv = T;
                jac.n_heads = g.n_heads;
                jac.n_kv_heads = g.n_heads;
                jac.head_dim = g.head_dim;
                jac.rot_dim = static_cast<uint32_t>(dl.rope.n_dims);
                jac.attn_scale = dl.attn_scale;
                jac.has_qk_norm = false;
                jac.apply_rope = true;
                jac.rope_interleaved = (dl.rope.mode == GGML_ROPE_TYPE_NORMAL);
                jac.has_attn_mask = false;
                jac.q_row_stride = 3u * H;
                jac.k_row_stride = 3u * H;
                jac.v_row_stride = 3u * H;
                jac.tag_act = kTagAct;
                jac.offset_q = b_qkv;
                jac.offset_k = b_qkv + static_cast<uint64_t>(H) * 2ULL;
                jac.offset_v = b_qkv + static_cast<uint64_t>(2u * H) * 2ULL;
                jac.offset_k_scratch = off_k_scr;
                jac.offset_v_scratch = off_v_scr;
                jac.offset_out = b_out;
                jac.tag_dynamic = kTagDyn;
                jac.offset_q_cos = plan.off_rope_cos;
                jac.offset_q_sin = plan.off_rope_sin;
                jac.offset_tail_mask = plan.off_tail_mask;
                jac.emit_end_barrier = true;
                jac.barrier_msg_id = take_msg();
                emit_joint_attention_4core(cmd, jac);
            }

            emit_dit_lin(M_bt, off_attn_out, off_proj_tmp, dl.o_w, 0ULL, false);
            {
                ResidualAddConfig ra;
                ra.M = M_bt;
                ra.hidden = H;
                ra.tag_a = kTagAct;
                ra.offset_a = off_hidden;
                ra.tag_b = kTagAct;
                ra.offset_b = off_proj_tmp;
                ra.tag_output = kTagAct;
                ra.offset_output = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_residual_add_4core(cmd, ra);
            }

            // SwiGLU FFN
            emit_ada_rms(off_hidden, off_norm, dof.ffn_nw, dl.ffn_norm.eps,
                         plan.off_dit_ffn_s[il], plan.off_dit_ffn_b[il]);
            {
                const auto& m1 = find_whisper_mat(plan.wslab, wbuf, dl.ffn_w1);
                const auto& m3 = find_whisper_mat(plan.wslab, wbuf, dl.ffn_w3);
                if (m1.is_dq2 && m3.is_dq2) {
                    Dq2MultiMatMulConfig mm;
                    mm.M = M_bt;
                    mm.K = m1.K;
                    mm.tag_input = kTagAct;
                    mm.offset_input = off_norm;
                    mm.emit_barriers = false;
                    auto add_p = [&](const WhisperPackedMat& m, uint64_t dst) {
                        Dq2MultiProjSpec pr;
                        pr.N = m.N_pad;
                        pr.group_size = m.group_size;
                        pr.weight_bits = m.weight_bits;
                        pr.weight_signed = false;
                        pr.sym_zp_bf16 = m.sym_zp_bf16;
                        pr.tag_output = kTagAct;
                        pr.offset_output = dst;
                        pr.tag_weight = m.weight_tag;
                        pr.offset_weight = m.w_offset;
                        pr.offset_weight_hi = m.w_hi_offset;
                        pr.tag_scale_zp = m.weight_tag;
                        pr.offset_scale_zp = m.q_offset;
                        mm.projs.push_back(pr);
                    };
                    add_p(m1, off_gate);
                    add_p(m3, off_up);
                    emit_dq2_multi_matmul_4core(cmd, mm);
                    cmd.emit_all_cores_barrier(take_msg());
                } else {
                    emit_dit_lin(M_bt, off_norm, off_gate, dl.ffn_w1, 0ULL, false);
                    emit_dit_lin(M_bt, off_norm, off_up, dl.ffn_w3, 0ULL, false);
                }
            }
            {
                SwiGluConfig sg;
                sg.M = M_bt;
                sg.ffn_size = dl.ffn_size;
                sg.act = GluAct::Silu;
                sg.tag_gate = kTagAct;
                sg.offset_gate = off_gate;
                sg.tag_up = kTagAct;
                sg.offset_up = off_up;
                sg.tag_output = kTagAct;
                sg.offset_output = off_gate;
                sg.emit_end_barrier = true;
                sg.barrier_msg_id = take_msg();
                emit_swiglu_4core(cmd, sg);
            }
            emit_dit_lin(M_bt, off_gate, off_proj_tmp, dl.ffn_w2, 0ULL, false);
            {
                ResidualAddConfig ra;
                ra.M = M_bt;
                ra.hidden = H;
                ra.tag_a = kTagAct;
                ra.offset_a = off_hidden;
                ra.tag_b = kTagAct;
                ra.offset_b = off_proj_tmp;
                ra.tag_output = kTagAct;
                ra.offset_output = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_residual_add_4core(cmd, ra);
            }

            if (off_skips[il] != 0ULL) {
                emit_copy_2d_bf16_4core(cmd, M_bt, H, kTagAct, off_hidden, H, 0u,
                                        kTagAct, off_skips[il], H, 0u, take_msg());
            }
            check_chunk();
        }

        // 5c. Post-DiT AdaRMSNorm + skip_linear(Concat(hidden, x_btc)) -> hidden
        emit_ada_rms(off_hidden, off_norm, off_dit_out_nw, g.dit_norm.eps, plan.off_dit_out_s, plan.off_dit_out_b);
        const uint32_t sl_in_dim = H + mel_dim;
        emit_copy_2d_bf16_4core(cmd, M_bt, H, kTagAct, off_norm, H, 0u,
                                kTagAct, off_skip_cat, sl_in_dim, 0u, take_msg());
        emit_copy_2d_bf16_4core(cmd, M_bt, mel_dim, kTagAct, off_x_btc, mel_dim, 0u,
                                kTagAct, off_skip_cat, sl_in_dim, H, take_msg());
        emit_dit_lin(M_bt, off_skip_cat, off_hidden, g.skip_linear_w, off_skip_lin_b, g.skip_linear_b != nullptr);

        // 5d. conv1 -> 8L WaveNet
        emit_dit_lin(M_bt, off_hidden, off_wn_act, g.conv1_w, off_conv1_b, g.conv1_b != nullptr);
        // Place batch b's [T, H] at off_wn_pad + (b*(T+4) + 2)*H*2
        for (uint32_t b = 0; b < B; ++b) {
            emit_copy_2d_bf16_4core(cmd, T, H,
                                    kTagAct, off_wn_act + static_cast<uint64_t>(b) * T * H * 2ULL, H, 0u,
                                    kTagAct, off_wn_pad + (static_cast<uint64_t>(b) * (T + 4u) + 2u) * H * 2ULL, H, 0u,
                                    take_msg());
        }

        for (size_t wi = 0; wi < g.wn_layers.size(); ++wi) {
            const auto& wl = g.wn_layers[wi];
            const auto& wo = woffs[wi];
            const uint32_t pad = wl.pad; // 2

            // ReflectPad1d(2, 2) per batch item + Conv1d(H -> 2*H, k=5)
            for (uint32_t b = 0; b < B; ++b) {
                const uint64_t b_pad = off_wn_pad + static_cast<uint64_t>(b) * (T + 2u * pad) * H * 2ULL;
                const uint64_t b_data = b_pad + static_cast<uint64_t>(pad) * H * 2ULL;
                for (uint32_t p = 0; p < pad; ++p) {
                    const uint32_t src_l = pad - p;
                    const uint32_t src_r = T - 2u - p;
                    emit_copy_2d_bf16_4core(cmd, 1u, H, kTagAct, b_data + static_cast<uint64_t>(src_l) * H * 2ULL, H, 0u,
                                            kTagAct, b_pad + static_cast<uint64_t>(p) * H * 2ULL, H, 0u, take_msg());
                    emit_copy_2d_bf16_4core(cmd, 1u, H, kTagAct, b_data + static_cast<uint64_t>(src_r) * H * 2ULL, H, 0u,
                                            kTagAct, b_pad + static_cast<uint64_t>(pad + T + p) * H * 2ULL, H, 0u, take_msg());
                }
                Conv1dConfig c1;
                c1.L_in = T;
                c1.C_in = H;
                c1.C_out = 2u * H;
                c1.kernel_size = wl.kernel_size;
                c1.stride = 1u;
                c1.padding = pad;
                c1.dilation = 1u;
                c1.tag_input = kTagAct;
                c1.tag_output = kTagAct;
                c1.tag_weight = kTagParams;
                c1.tag_bias = kTagParams;
                c1.offset_input = b_pad;
                c1.offset_output = off_wn_conv + static_cast<uint64_t>(b) * T * 2u * H * 2ULL;
                c1.offset_weight = wo.in_w;
                c1.offset_bias = wo.in_b;
                c1.auto_zero_pad_rows = false;
                c1.has_bias = (wl.in_b != nullptr);
                c1.post_act = MatMulPostAct::None;
                c1.emit_barriers = true;
                c1.start_msg_id = take_msg();
                c1.end_msg_id = take_msg();
                emit_conv1d_4core(cmd, c1);

                WaveNetGatedActConfig wg;
                wg.M = T;
                wg.C = H;
                wg.has_cond_bias = true;
                wg.tag_in = kTagAct;
                wg.tag_out = kTagAct;
                wg.tag_cond = kTagDyn;
                wg.offset_in = c1.offset_output;
                wg.offset_out = off_wn_act + static_cast<uint64_t>(b) * T * H * 2ULL;
                wg.offset_cond = plan.off_wn_g[wi] + static_cast<uint64_t>(b) * 2u * H * 4ULL;
                wg.emit_end_barrier = true;
                wg.barrier_msg_id = take_msg();
                emit_wavenet_gated_act_4core(cmd, wg);
            }

            // 1x1 res_skip_layer: [B*T, H] -> [B*T, 2*H] (or [B*T, H] on last layer)
            Bf16MatMulConfig rsm;
            rsm.M = M_bt;
            rsm.K = H;
            rsm.N = wo.rs_out_c;
            rsm.tag_input = kTagAct;
            rsm.offset_input = off_wn_act;
            rsm.tag_output = kTagAct;
            rsm.offset_output = off_wn_conv;
            rsm.tag_weight = kTagParams;
            rsm.offset_weight = wo.rs_w;
            rsm.has_bias = (wl.res_skip_b != nullptr);
            rsm.tag_bias = kTagParams;
            rsm.offset_bias = wo.rs_b;
            rsm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, rsm);
            cmd.emit_all_cores_barrier(take_msg());

            if (wi + 1u < g.wn_layers.size()) {
                // Split res [0..H) and skip [H..2*H) from off_wn_conv [B*T, 2*H]
                emit_copy_2d_bf16_4core(cmd, M_bt, H, kTagAct, off_wn_conv, 2u * H, 0u,
                                        kTagAct, off_proj_tmp, H, 0u, take_msg());
                for (uint32_t b = 0; b < B; ++b) {
                    ResidualAddConfig ra;
                    ra.M = T;
                    ra.hidden = H;
                    ra.tag_a = kTagAct;
                    ra.offset_a = off_wn_pad + (static_cast<uint64_t>(b) * (T + 2u * pad) + pad) * H * 2ULL;
                    ra.tag_b = kTagAct;
                    ra.offset_b = off_proj_tmp + static_cast<uint64_t>(b) * T * H * 2ULL;
                    ra.tag_output = kTagAct;
                    ra.offset_output = ra.offset_a;
                    ra.emit_end_barrier = (b + 1u == B);
                    ra.barrier_msg_id = take_msg();
                    emit_residual_add_4core(cmd, ra);
                }
                emit_copy_2d_bf16_4core(cmd, M_bt, H, kTagAct, off_wn_conv, 2u * H, H,
                                        kTagAct, off_proj_tmp, H, 0u, take_msg());
                if (wi == 0) {
                    emit_copy_2d_bf16_4core(cmd, M_bt, H, kTagAct, off_proj_tmp, H, 0u,
                                            kTagAct, off_wn_acc, H, 0u, take_msg());
                } else {
                    ResidualAddConfig ra;
                    ra.M = M_bt;
                    ra.hidden = H;
                    ra.tag_a = kTagAct;
                    ra.offset_a = off_wn_acc;
                    ra.tag_b = kTagAct;
                    ra.offset_b = off_proj_tmp;
                    ra.tag_output = kTagAct;
                    ra.offset_output = off_wn_acc;
                    ra.emit_end_barrier = true;
                    ra.barrier_msg_id = take_msg();
                    emit_residual_add_4core(cmd, ra);
                }
            } else {
                ResidualAddConfig ra;
                ra.M = M_bt;
                ra.hidden = H;
                ra.tag_a = kTagAct;
                ra.offset_a = off_wn_acc;
                ra.tag_b = kTagAct;
                ra.offset_b = off_wn_conv;
                ra.tag_output = kTagAct;
                ra.offset_output = off_wn_acc;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_residual_add_4core(cmd, ra);
            }
            check_chunk();
        }

        // 5e. hidden = wn_acc + res_projection(hidden) -> Final Layer (unweighted LN + ChannelAffine + Linear) -> conv2
        emit_dit_lin(M_bt, off_hidden, off_proj_tmp, g.res_proj_w, off_res_proj_b, g.res_proj_b != nullptr);
        {
            ResidualLayerNormConfig rln;
            rln.M = M_bt;
            rln.hidden = H;
            rln.eps = g.final_ln_eps;
            rln.has_bias = false;
            rln.tag_a = kTagAct;
            rln.offset_a = off_wn_acc;
            rln.tag_b = kTagAct;
            rln.offset_b = off_proj_tmp;
            rln.tag_weight = kTagParams;
            rln.offset_weight = off_ones_h;
            rln.tag_hidden_out = kTagAct;
            rln.offset_hidden_out = off_hidden;
            rln.tag_norm_out = kTagAct;
            rln.offset_norm_out = off_norm;
            rln.emit_end_barrier = true;
            rln.barrier_msg_id = take_msg();
            emit_residual_layernorm_4core(cmd, rln);
        }
        for (uint32_t b = 0; b < B; ++b) {
            ChannelAffineConfig ca;
            ca.M = T;
            ca.N = H;
            ca.has_scale = true;
            ca.has_bias = true;
            ca.tag_in = kTagAct;
            ca.tag_out = kTagAct;
            ca.tag_params = kTagDyn;
            ca.offset_in = off_norm + static_cast<uint64_t>(b) * T * H * 2ULL;
            ca.offset_out = ca.offset_in;
            ca.offset_scale = plan.off_final_s + static_cast<uint64_t>(b) * H * 4ULL;
            ca.offset_bias = plan.off_final_b + static_cast<uint64_t>(b) * H * 4ULL;
            ca.emit_end_barrier = (b + 1u == B);
            ca.barrier_msg_id = take_msg();
            emit_channel_affine_4core(cmd, ca);
        }
        emit_dit_lin(M_bt, off_norm, off_hidden, g.final_lin_w, off_final_lin_b, g.final_lin_b != nullptr);
        {
            Bf16MatMulConfig c2m;
            c2m.M = M_bt;
            c2m.K = H;
            c2m.N = mel_pad;
            c2m.tag_input = kTagAct;
            c2m.offset_input = off_hidden;
            c2m.tag_output = kTagAct;
            c2m.offset_output = off_out_mel;
            c2m.tag_weight = kTagParams;
            c2m.offset_weight = off_conv2_w;
            c2m.has_bias = (g.conv2_b != nullptr);
            c2m.tag_bias = kTagParams;
            c2m.offset_bias = off_conv2_b;
            c2m.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, c2m);
            cmd.emit_all_cores_barrier(take_msg());
        }

        cmd.finalize();
        plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, mmap));
        pit = cs.audio_dit_plans.emplace(pkey, std::move(plan)).first;
        cs.audio_dit_lru.push_back(pkey);
    }
    auto& plan = pit->second;

    // 6. Stage per-Euler-step inputs (x_bct, prompt_bct, cond_btc, style_bc, positions, timestep_b)
    {
        auto x_raw = fetch_tensor_as_f32_flat(g.x_bct);         // [B, mel, T]
        auto pr_raw = fetch_tensor_as_f32_flat(g.prompt_bct);   // [B, mel, T]
        auto cond_raw = fetch_tensor_as_f32_flat(g.cond_btc);   // [B, T, H]
        auto sty_raw = fetch_tensor_as_f32_flat(g.style_bc);    // [B, style]

        std::vector<uint16_t> merge_bf(static_cast<size_t>(M_bt) * merge_in_dim, 0u);
        std::vector<uint16_t> x_btc_bf(static_cast<size_t>(M_bt) * mel_dim, 0u);
        const uint32_t style_col = 2u * mel_dim + H;
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<uint16_t> sty_bf(g.style_dim);
            f32_to_bf16_vec(sty_raw.data() + static_cast<size_t>(b) * g.style_dim, sty_bf.data(), g.style_dim);
            for (uint32_t t = 0; t < T; ++t) {
                uint16_t* mr = merge_bf.data() + static_cast<size_t>(b * T + t) * merge_in_dim;
                uint16_t* xr = x_btc_bf.data() + static_cast<size_t>(b * T + t) * mel_dim;
                for (uint32_t c = 0; c < mel_dim; ++c) {
                    const uint16_t xv = f32_to_bf16(x_raw[(static_cast<size_t>(b) * mel_dim + c) * T + t]);
                    const uint16_t pv = f32_to_bf16(pr_raw[(static_cast<size_t>(b) * mel_dim + c) * T + t]);
                    mr[c] = xv;
                    mr[mel_dim + c] = pv;
                    xr[c] = xv;
                }
                std::memcpy(mr + style_col, sty_bf.data(), g.style_dim * sizeof(uint16_t));
            }
        }
        // off_cond_raw is at offset 0 of act_ion
        upload_f32_as_bf16_slice(plan.act_ion, 0ULL, cond_raw.data(), cond_raw.size(), mmap);
        upload_bf16_slice(plan.act_ion, plan.off_in_merge, merge_bf.data(), merge_bf.size(), mmap);
        upload_bf16_slice(plan.act_ion, plan.off_x_btc, x_btc_bf.data(), x_btc_bf.size(), mmap);
    }

    {
        auto raw_pos = fetch_tensor_i64_flat(g.positions);
        std::vector<int32_t> pos(T, 0);
        for (uint32_t i = 0; i < T && i < raw_pos.size(); ++i) pos[i] = static_cast<int32_t>(raw_pos[i]);
        const size_t cs_elems = static_cast<size_t>(T) * (g.head_dim / 2u);
        std::vector<float> cos_b(cs_elems), sin_b(cs_elems);
        compute_ggml_rope_cos_sin_fast(plan.rope_table, pos.data(), T, cos_b.data(), sin_b.data());
        plan.dyn_ion.upload(cos_b.data(), cs_elems * sizeof(float), plan.off_rope_cos);
        plan.dyn_ion.upload(sin_b.data(), cs_elems * sizeof(float), plan.off_rope_sin);
    }

    // Compute tiny timestep MLPs & per-batch modulation vectors on host (< 0.15 ms) and upload to dyn_ion
    {
        auto ts_b = fetch_tensor_as_f32_flat(g.timestep_b);
        std::vector<float> t1_bh, t2_bh;
        host_timestep_emb(ts_b.data(), B, plan.t1_freqs, plan.t1_w0, plan.t1_b0, plan.t1_w2, plan.t1_b2, H, t1_bh);
        host_timestep_emb(ts_b.data(), B, plan.t2_freqs, plan.t2_w0, plan.t2_b0, plan.t2_w2, plan.t2_b2, H, t2_bh);

        std::vector<float> sb_buf(static_cast<size_t>(B) * 2u * H);
        std::vector<float> s_out(static_cast<size_t>(B) * H), b_out(static_cast<size_t>(B) * H);
        auto upload_mod_sb = [&](const AudioDitCfmPlan::ModLin& mod, uint64_t off_s, uint64_t off_b,
                                 const float* emb_bh, bool shift_first_add_one) {
            host_mod_linear(emb_bh, B, mod, sb_buf.data());
            for (uint32_t b = 0; b < B; ++b) {
                const float* row = sb_buf.data() + static_cast<size_t>(b) * 2u * H;
                if (shift_first_add_one) {
                    std::memcpy(b_out.data() + static_cast<size_t>(b) * H, row, H * sizeof(float));
                    for (uint32_t i = 0; i < H; ++i) s_out[static_cast<size_t>(b) * H + i] = row[H + i] + 1.0f;
                } else {
                    std::memcpy(s_out.data() + static_cast<size_t>(b) * H, row, H * sizeof(float));
                    std::memcpy(b_out.data() + static_cast<size_t>(b) * H, row + H, H * sizeof(float));
                }
            }
            plan.dyn_ion.upload(s_out.data(), s_out.size() * sizeof(float), off_s);
            plan.dyn_ion.upload(b_out.data(), b_out.size() * sizeof(float), off_b);
        };

        for (size_t i = 0; i < g.dit_layers.size(); ++i) {
            upload_mod_sb(plan.dit_attn_mod[i], plan.off_dit_attn_s[i], plan.off_dit_attn_b[i], t1_bh.data(), false);
            upload_mod_sb(plan.dit_ffn_mod[i], plan.off_dit_ffn_s[i], plan.off_dit_ffn_b[i], t1_bh.data(), false);
        }
        upload_mod_sb(plan.dit_out_mod, plan.off_dit_out_s, plan.off_dit_out_b, t1_bh.data(), false);

        std::vector<float> t1_silu(t1_bh.size());
        for (size_t i = 0; i < t1_bh.size(); ++i) t1_silu[i] = t1_bh[i] / (1.0f + std::exp(-t1_bh[i]));
        upload_mod_sb(plan.final_mod, plan.off_final_s, plan.off_final_b, t1_silu.data(), true);

        const uint32_t wn_total_c = plan.wn_cond_mod.out_d;
        std::vector<float> wn_all(static_cast<size_t>(B) * wn_total_c);
        host_mod_linear(t2_bh.data(), B, plan.wn_cond_mod, wn_all.data());
        std::vector<float> gl_buf(static_cast<size_t>(B) * 2u * H);
        for (size_t wi = 0; wi < g.wn_layers.size(); ++wi) {
            for (uint32_t b = 0; b < B; ++b) {
                std::memcpy(gl_buf.data() + static_cast<size_t>(b) * 2u * H,
                            wn_all.data() + static_cast<size_t>(b) * wn_total_c + wi * 2u * H,
                            2u * H * sizeof(float));
            }
            plan.dyn_ion.upload(gl_buf.data(), gl_buf.size() * sizeof(float), plan.off_wn_g[wi]);
        }
    }

    // 7. Launch compiled chunk(s)
    {
        AsyncScopeGuard async_guard(*rt);
        MultiFullnetRequest& req = ctx.launch_req;
        for (size_t pi = 0; pi < plan.progs.size(); ++pi) {
            req.reset_keep_capacity();
            req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
            req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            if (plan.wslab.ion.valid()) {
                req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
            }
            req.inputs.push_back({plan.params_ion.device_addr(), make_tagged_addr(19u, 0), 0});
            req.inputs.push_back({plan.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
            req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
            plan.progs[pi].fill_request(req);
            if (pi + 1u < plan.progs.size()) rt->launch_async(req);
            else rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
        }
        rt->sync_if_inflight();
        async_guard.dismiss();
    }

    // 8. Download [B*T, mel_pad] BF16 -> transpose to [B, mel, T] F32
    std::vector<float> out_btc(static_cast<size_t>(M_bt) * mel_pad);
    download_bf16_as_f32_slice(plan.act_ion, plan.off_out_mel, out_btc.data(), out_btc.size(), mmap);
    std::vector<float> out_bct(static_cast<size_t>(B) * mel_dim * T);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t t = 0; t < T; ++t) {
            const float* sr = out_btc.data() + static_cast<size_t>(b * T + t) * mel_pad;
            for (uint32_t c = 0; c < mel_dim; ++c) {
                out_bct[(static_cast<size_t>(b) * mel_dim + c) * T + t] = sr[c];
            }
        }
    }
    store_f32_to_tensor(g.output_bct, out_bct);

    if (ctx.debug && ctx.stats.llm_fused_calls < 12) {
        std::fprintf(stderr, "[cv84x6-audio] FUSED AudioDitCfm: B=%u T=%u H=%u DiT=%zuL WN=%zuL chunks=%zu\n",
                     B, T, H, g.dit_layers.size(), g.wn_layers.size(), plan.progs.size());
    }
    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ============================================================================
// Pure-Topology 1-Launch Audio Hybrid GDN + GQA-Attn + Latent-MoE + AttnRes
// Decode Executor (e.g. ZONOS3-Mini 11L Hybrid Backbone: 9 GDN + 2 Attn + 10 MoE)
// ============================================================================

struct MatchedHybridLayer {
    bool is_gdn = false;
    bool is_moe = false;
    const ggml_tensor* attn_norm_w = nullptr;
    float attn_norm_eps = 1e-5f;
    const ggml_tensor* ffn_norm_w = nullptr;
    float ffn_norm_eps = 1e-5f;
    const ggml_tensor* wo_w = nullptr;

    // GDN mixer
    const ggml_tensor* gdn_in_w = nullptr;
    const ggml_tensor* gdn_conv_w = nullptr;
    const ggml_tensor* gdn_a_log = nullptr;
    const ggml_tensor* gdn_dt_bias = nullptr;
    const ggml_tensor* gdn_norm_w = nullptr;
    const ggml_tensor* gdn_state_tensor = nullptr;
    const ggml_tensor* gdn_history_tensor = nullptr;
    float gdn_norm_eps = 1e-5f;
    uint32_t gdn_heads = 0;
    uint32_t gdn_head_dim = 0;

    // Global Attention mixer
    const ggml_tensor* attn_gate_w = nullptr;
    const ggml_tensor* wq_w = nullptr;
    const ggml_tensor* wk_w = nullptr;
    const ggml_tensor* wv_w = nullptr;
    const ggml_tensor* attn_temp = nullptr;
    const ggml_tensor* k_cache = nullptr;
    const ggml_tensor* v_cache = nullptr;
    float qk_norm_eps = 1e-6f;
    float attn_scale = 0.0f;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t kv_capacity = 0;
    RopeOpSpec rope;

    // Dense SwiGLU FFN
    const ggml_tensor* ffn_gate_w = nullptr;
    const ggml_tensor* ffn_up_w = nullptr;
    const ggml_tensor* ffn_down_w = nullptr;
    uint32_t dense_ffn_size = 0;

    // Latent MoE FFN
    const ggml_tensor* router_norm_w = nullptr;
    float router_norm_eps = 1e-5f;
    const ggml_tensor* router_w = nullptr;
    const ggml_tensor* router_bias = nullptr;
    const ggml_tensor* latent_down_w = nullptr;
    const ggml_tensor* latent_up_w = nullptr;
    const ggml_tensor* gate_exps_w = nullptr;
    const ggml_tensor* up_exps_w = nullptr;
    const ggml_tensor* down_exps_w = nullptr;
    uint32_t latent_dim = 0;
    uint32_t exp_ffn_size = 0;
    uint32_t n_experts = 0;
    uint32_t top_k = 0;
};

struct MatchedAudioHybridGraph {
    const ggml_tensor* logits_out = nullptr;
    const ggml_tensor* output_w = nullptr;
    const ggml_tensor* output_norm_w = nullptr;
    const ggml_tensor* attnres_q_w = nullptr;
    const ggml_tensor* ids_tensor = nullptr;
    const ggml_tensor* pos_tensor = nullptr;
    const ggml_tensor* kv_rows_tensor = nullptr;
    const ggml_tensor* attn_mask_tensor = nullptr;
    std::vector<std::pair<const ggml_tensor*, size_t>> emb_tables; // (table, byte_off in ids_tensor)
    std::vector<MatchedHybridLayer> layers;
    float rms_eps = 1e-5f;
    float logit_softcap = 0.0f;
    uint32_t H = 0;
    uint32_t n_queries = 0;
    uint32_t out_vocab_total = 0;
    uint64_t slab_hash = 0;
};

bool match_audio_hybrid_gdn_moe_graph(const ggml_cgraph* cgraph, MatchedAudioHybridGraph& out) {
    out = MatchedAudioHybridGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 600 || n_nodes > 3500) return false;

    auto hdbg = [&](const char*, const ggml_tensor* = nullptr, int = -1) -> bool { return false; };

    const ggml_tensor* last = ggml_graph_node(cg, n_nodes - 1);
    if (!last || last->type != GGML_TYPE_F32) return hdbg("last_type", last);
    out.logits_out = last;

    // 1. Optional logit softcap: SCALE(TANH(SCALE(logits, 1/cap)), cap)
    const ggml_tensor* cur = ac_strip_reshape_cont(last);
    if (cur && cur->op == GGML_OP_SCALE && cur->src[0]) {
        const float cap = ac_op_f32(cur, 0);
        const ggml_tensor* th = nullptr;
        if (cap > 0.0f && ac_match_unary(cur->src[0], GGML_UNARY_OP_TANH, th)) {
            th = ac_strip_reshape_cont(th);
            if (th && th->op == GGML_OP_SCALE && th->src[0]) {
                out.logit_softcap = cap;
                cur = ac_strip_reshape_cont(th->src[0]);
            }
        }
    }

    // 2. Output projection: MUL_MAT(output_w, RMS_NORM(last_mixed) * output_norm_w)
    const ggml_tensor* head_in = nullptr;
    const ggml_tensor* b_unused = nullptr;
    if (!ac_match_linear(cur, head_in, out.output_w, b_unused) || b_unused != nullptr) return hdbg("head_lin", cur);
    // Currently focus on M == 1 decode (single-row head)
    if (cur->ne[1] != 1 && (cur->ne[1] * cur->ne[2] != 1)) {
        // Check flattened rows of head_in
        const ggml_tensor* hi_s = ac_strip_reshape_cont(head_in);
        if (!hi_s || ggml_nelements(hi_s) != out.output_w->ne[0]) return hdbg("m_ne1", hi_s);
    }
    out.H = static_cast<uint32_t>(out.output_w->ne[0]);
    out.out_vocab_total = static_cast<uint32_t>(out.output_w->ne[1]);
    if (out.H < 128u || (out.H % 64u) != 0) return hdbg("H_align", out.output_w);

    const ggml_tensor* last_mixed = nullptr;
    bool is_ln = false;
    if (!ac_match_norm(head_in, last_mixed, out.output_norm_w, b_unused, out.rms_eps, is_ln) || is_ln) {
        return hdbg("out_norm", head_in);
    }

    // 3. Match final AttnRes::mix -> collect ALL 2*L+1 sources & attnres_q_w
    const ggml_tensor* add_cur = ac_strip_reshape_cont(last_mixed);
    if (!add_cur || add_cur->op != GGML_OP_ADD || !add_cur->src[0] || !add_cur->src[1]) return hdbg("ar_add", add_cur);
    const ggml_tensor* slice_n = ac_strip_views(add_cur->src[1], true);
    if (!slice_n || slice_n->op != GGML_OP_MUL || !slice_n->src[0] || !slice_n->src[1]) return hdbg("ar_mul", slice_n);

    const ggml_tensor* sources_cat = nullptr;
    const ggml_tensor* weights_sm = nullptr;
    for (int side = 0; side < 2; ++side) {
        const ggml_tensor* s = ac_strip_views(slice_n->src[side], true);
        if (s && s->op == GGML_OP_SOFT_MAX) weights_sm = s;
        else if (s && s->op == GGML_OP_CONCAT) sources_cat = s;
    }
    if (!sources_cat || !weights_sm || !weights_sm->src[0]) return hdbg("ar_cat_sm", slice_n);

    // Extract attnres_q_w from scores_cat behind weights_sm
    {
        const ggml_tensor* sc_cat = ac_strip_views(weights_sm->src[0], true);
        while (sc_cat && sc_cat->op == GGML_OP_CONCAT && sc_cat->src[1]) {
            const ggml_tensor* sc_item = ac_strip_views(sc_cat->src[1], true);
            const ggml_tensor* sc_in = nullptr;
            const ggml_tensor* qw = nullptr;
            if (ac_match_linear(sc_item, sc_in, qw, b_unused)) {
                out.attnres_q_w = qw;
                break;
            }
            sc_cat = ac_strip_views(sc_cat->src[0], true);
        }
        if (!out.attnres_q_w || out.attnres_q_w->ne[0] != static_cast<int64_t>(out.H)) return hdbg("ar_qw", weights_sm->src[0]);
        out.n_queries = static_cast<uint32_t>(out.attnres_q_w->ne[1]);
    }

    // Collect all sources in forward order from sources_cat
    std::vector<const ggml_tensor*> rev_sources;
    {
        const ggml_tensor* s_cur = sources_cat;
        while (s_cur && s_cur->op == GGML_OP_CONCAT && s_cur->src[0] && s_cur->src[1]) {
            rev_sources.push_back(ac_strip_views(s_cur->src[1], true));
            s_cur = ac_strip_views(s_cur->src[0], true);
        }
        if (s_cur) rev_sources.push_back(s_cur);
    }
    if (rev_sources.size() < 5u || (rev_sources.size() % 2u) != 1u) return hdbg("src_cnt", sources_cat, (int)rev_sources.size());
    if (rev_sources.size() != out.n_queries) return hdbg("src_nq", sources_cat, (int)rev_sources.size());
    std::vector<const ggml_tensor*> sources(rev_sources.rbegin(), rev_sources.rend());
    const size_t n_layers = (sources.size() - 1u) / 2u;

    // 4. Match initial embed: sources[0] = RMS_NORM(sum_c GET_ROWS(table_c, VIEW(ids_tensor, off_c)))
    {
        const ggml_tensor* emb_rn = ac_strip_reshape_cont(sources[0]);
        if (!emb_rn || emb_rn->op != GGML_OP_RMS_NORM || !emb_rn->src[0]) return hdbg("emb_rn", sources[0]);
        const ggml_tensor* e_cur = ac_strip_reshape_cont(emb_rn->src[0]);
        // Only match pure decode embed (ADD chain of GET_ROWS, no prefill keep/cond MUL)
        std::vector<std::pair<const ggml_tensor*, size_t>> rev_embs;
        auto push_get_rows = [&](const ggml_tensor* n) -> bool {
            n = ac_strip_reshape_cont(n);
            if (!n || n->op != GGML_OP_GET_ROWS || !n->src[0] || !n->src[1]) return hdbg("emb_gr", n);
            const ggml_tensor* tbl = ac_strip_views(n->src[0], true);
            const ggml_tensor* idx = n->src[1];
            if (!ac_is_leaf(tbl) || tbl->ne[0] != static_cast<int64_t>(out.H)) return hdbg("emb_tbl", tbl);
            size_t byte_off = 0;
            const ggml_tensor* base_ids = idx;
            for (int hop = 0; hop < 4 && base_ids; ++hop) {
                if (base_ids->op == GGML_OP_VIEW && base_ids->src[0]) {
                    byte_off += base_ids->view_offs;
                    base_ids = base_ids->src[0];
                } else if ((base_ids->op == GGML_OP_CONT || base_ids->op == GGML_OP_RESHAPE) && base_ids->src[0]) {
                    base_ids = base_ids->src[0];
                } else {
                    break;
                }
            }
            if (!ac_is_leaf(base_ids) || base_ids->type != GGML_TYPE_I32) return hdbg("emb_ids", base_ids);
            if (!out.ids_tensor) out.ids_tensor = base_ids;
            else if (out.ids_tensor != base_ids) return hdbg("emb_ids_mm", base_ids);
            if (idx->ne[0] != 1) return hdbg("emb_m1", idx); // M == 1 decode
            rev_embs.push_back({tbl, byte_off});
            return true;
        };
        while (e_cur && e_cur->op == GGML_OP_ADD && e_cur->src[0] && e_cur->src[1]) {
            if (!push_get_rows(e_cur->src[1])) return false;
            e_cur = ac_strip_reshape_cont(e_cur->src[0]);
        }
        if (!push_get_rows(e_cur)) return false;
        out.emb_tables.assign(rev_embs.rbegin(), rev_embs.rend());
    }

    // 5. Match all L layers (each has mixer = sources[2*l+1] and ffn = sources[2*l+2])
    out.layers.resize(n_layers);
    for (size_t il = 0; il < n_layers; ++il) {
        auto& ly = out.layers[il];

        // --- 5a. Mixer ---
        const ggml_tensor* mix_in = nullptr;
        if (!ac_match_linear(sources[2u * il + 1u], mix_in, ly.wo_w, b_unused)) return hdbg("mix_wo", sources[2u * il + 1u], (int)il);
        const ggml_tensor* mul_m = ac_strip_views(mix_in, true);
        if (!mul_m || mul_m->op != GGML_OP_MUL || !mul_m->src[0] || !mul_m->src[1]) return hdbg("mix_mul", mul_m, (int)il);

        // Check if GDN (one operand is SiLU(z), other is RMSNorm(VIEW(GATED_DELTA_NET)))
        const ggml_tensor* z_in = nullptr;
        const ggml_tensor* gdn_normed = nullptr;
        if (ac_match_unary(mul_m->src[1], GGML_UNARY_OP_SILU, z_in)) {
            gdn_normed = mul_m->src[0];
        } else if (ac_match_unary(mul_m->src[0], GGML_UNARY_OP_SILU, z_in)) {
            gdn_normed = mul_m->src[1];
        }
        if (z_in && gdn_normed) {
            ly.is_gdn = true;
            const ggml_tensor* gdn_view = nullptr;
            bool gdn_is_ln = false;
            if (!ac_match_norm(gdn_normed, gdn_view, ly.gdn_norm_w, b_unused, ly.gdn_norm_eps, gdn_is_ln) || gdn_is_ln) {
                return hdbg("gdn_norm", gdn_normed, (int)il);
            }
            const ggml_tensor* gdn_node = ac_strip_views(gdn_view, true);
            if (!gdn_node || gdn_node->op != GGML_OP_GATED_DELTA_NET || !gdn_node->src[0] ||
                !gdn_node->src[1] || !gdn_node->src[2] || !gdn_node->src[3] ||
                !gdn_node->src[4] || !gdn_node->src[5]) {
                return hdbg("gdn_op", gdn_node, (int)il);
            }
            ly.gdn_head_dim = static_cast<uint32_t>(gdn_node->src[2]->ne[0]);
            ly.gdn_heads = static_cast<uint32_t>(gdn_node->src[2]->ne[1]);
            ly.gdn_state_tensor = ac_strip_views(gdn_node->src[5], false);
            if (!ac_is_leaf(ly.gdn_state_tensor)) return hdbg("gdn_st", ly.gdn_state_tensor, (int)il);

            // Trace z_in back to gdn_in_w and attn_norm_w
            const ggml_tensor* gdn_mixed = ac_strip_views(z_in, true);
            const ggml_tensor* gdn_norm_in = nullptr;
            if (!ac_match_linear(gdn_mixed, gdn_norm_in, ly.gdn_in_w, b_unused)) return hdbg("gdn_in", gdn_mixed, (int)il);
            const ggml_tensor* dummy_x = nullptr;
            bool a_ln = false;
            if (!ac_match_norm(gdn_norm_in, dummy_x, ly.attn_norm_w, b_unused, ly.attn_norm_eps, a_ln) || a_ln) {
                return hdbg("gdn_anorm", gdn_norm_in, (int)il);
            }

            // Trace V -> SILU -> SSM_CONV(CONCAT(history, qkv), conv_w)
            const ggml_tensor* v_src = ac_strip_views(gdn_node->src[2], true);
            const ggml_tensor* ssm_n = nullptr;
            if (!ac_match_unary(v_src, GGML_UNARY_OP_SILU, ssm_n)) return hdbg("gdn_vsilu", v_src, (int)il);
            ssm_n = ac_strip_views(ssm_n, true);
            if (!ssm_n || ssm_n->op != GGML_OP_SSM_CONV || !ssm_n->src[0] || !ssm_n->src[1]) return hdbg("gdn_ssm", ssm_n, (int)il);
            ly.gdn_conv_w = ac_strip_views(ssm_n->src[1], true);
            if (!ac_is_leaf(ly.gdn_conv_w)) return hdbg("gdn_cw", ly.gdn_conv_w, (int)il);
            const ggml_tensor* win_cat = ac_strip_views(ssm_n->src[0], true);
            if (!win_cat || win_cat->op != GGML_OP_CONCAT || !win_cat->src[0]) return hdbg("gdn_wcat", win_cat, (int)il);
            ly.gdn_history_tensor = ac_strip_views(win_cat->src[0], false);
            if (!ac_is_leaf(ly.gdn_history_tensor)) return hdbg("gdn_hist", ly.gdn_history_tensor, (int)il);

            // Trace decay -> SCALE(MUL(SOFTPLUS(ADD(a, dt_bias)), EXP(a_log)), -1)
            const ggml_tensor* dec_n = ac_strip_views(gdn_node->src[3], true);
            if (!dec_n || dec_n->op != GGML_OP_SCALE || !dec_n->src[0]) return hdbg("gdn_dec", dec_n, (int)il);
            const ggml_tensor* dm = ac_strip_views(dec_n->src[0], true);
            if (!dm || dm->op != GGML_OP_MUL || !dm->src[0] || !dm->src[1]) return hdbg("gdn_dm", dm, (int)il);
            const ggml_tensor* sp_n = nullptr;
            const ggml_tensor* exp_n = nullptr;
            if (ac_match_unary(dm->src[0], GGML_UNARY_OP_EXP, exp_n)) sp_n = dm->src[1];
            else if (ac_match_unary(dm->src[1], GGML_UNARY_OP_EXP, exp_n)) sp_n = dm->src[0];
            else return hdbg("gdn_exp", dm, (int)il);
            ly.gdn_a_log = ac_strip_views(exp_n, true);
            if (!ac_is_leaf(ly.gdn_a_log)) return hdbg("gdn_alog", ly.gdn_a_log, (int)il);
            const ggml_tensor* sp_in = nullptr;
            if (!ac_match_unary(sp_n, GGML_UNARY_OP_SOFTPLUS, sp_in)) {
                // ggml_softplus may be GGML_OP_SOFTPLUS or UNARY
                const ggml_tensor* spu = ac_strip_views(sp_n, true);
                if (!spu || !spu->src[0]) return hdbg("gdn_sp", spu, (int)il);
                sp_in = spu->src[0];
            }
            const ggml_tensor* dt_add = ac_strip_views(sp_in, true);
            if (!dt_add || dt_add->op != GGML_OP_ADD || !dt_add->src[0] || !dt_add->src[1]) return hdbg("gdn_dtadd", dt_add, (int)il);
            if (const ggml_tensor* d1 = ac_extract_1d_leaf(dt_add->src[1])) ly.gdn_dt_bias = d1;
            else if (const ggml_tensor* d0 = ac_extract_1d_leaf(dt_add->src[0])) ly.gdn_dt_bias = d0;
            else return hdbg("gdn_dt", dt_add, (int)il);
        } else {
            // Global Attention: MUL(attn_out, SIGMOID(Linear(attn_gate_w, x)))
            ly.is_gdn = false;
            const ggml_tensor* gate_lin = nullptr;
            const ggml_tensor* attn_out = nullptr;
            if (ac_match_unary(mul_m->src[1], GGML_UNARY_OP_SIGMOID, gate_lin)) {
                attn_out = mul_m->src[0];
            } else if (ac_match_unary(mul_m->src[0], GGML_UNARY_OP_SIGMOID, gate_lin)) {
                attn_out = mul_m->src[1];
            } else {
                return hdbg("att_sig", mul_m, (int)il);
            }
            const ggml_tensor* attn_norm_out = nullptr;
            if (!ac_match_linear(gate_lin, attn_norm_out, ly.attn_gate_w, b_unused)) return hdbg("att_glin", gate_lin, (int)il);
            const ggml_tensor* dummy_x = nullptr;
            bool a_ln = false;
            if (!ac_match_norm(attn_norm_out, dummy_x, ly.attn_norm_w, b_unused, ly.attn_norm_eps, a_ln) || a_ln) {
                return hdbg("att_anorm", attn_norm_out, (int)il);
            }

            // attn_out = MUL_MAT(vt, SOFT_MAX_EXT(MUL_MAT(k4, q4), mask, scale))
            const ggml_tensor* sv_mm = ac_strip_views(attn_out, true);
            if (!sv_mm || sv_mm->op != GGML_OP_MUL_MAT || !sv_mm->src[0] || !sv_mm->src[1]) return hdbg("att_sv", sv_mm, (int)il);
            const ggml_tensor* vset = ac_strip_views(sv_mm->src[0], true);
            const ggml_tensor* sm = ac_strip_views(sv_mm->src[1], true);
            // GGML_OP_SET_ROWS(dst_cache, new_vals, indices): src[0]=new_vals, src[1]=indices, src[2]=dst_cache
            if (!vset || vset->op != GGML_OP_SET_ROWS || !vset->src[0] || !vset->src[1] || !vset->src[2]) return hdbg("att_vset", vset, (int)il);
            if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0] || !sm->src[1]) return hdbg("att_sm", sm, (int)il);
            ly.attn_scale = ac_op_f32(sm, 0);
            if (!out.attn_mask_tensor) out.attn_mask_tensor = sm->src[1];
            else if (out.attn_mask_tensor != sm->src[1]) return hdbg("att_mask_mm", sm->src[1], (int)il);
            if (!out.kv_rows_tensor) out.kv_rows_tensor = vset->src[1];
            else if (out.kv_rows_tensor != vset->src[1]) return hdbg("att_kvr_mm", vset->src[1], (int)il);
            ly.v_cache = ac_strip_views(vset->src[2], false);
            if (!ac_is_leaf(ly.v_cache)) return hdbg("att_vc", ly.v_cache, (int)il);

            const ggml_tensor* qk_mm = ac_strip_views(sm->src[0], true);
            if (!qk_mm || qk_mm->op != GGML_OP_MUL_MAT || !qk_mm->src[0] || !qk_mm->src[1]) return hdbg("att_qk", qk_mm, (int)il);
            const ggml_tensor* kset = ac_strip_views(qk_mm->src[0], true);
            const ggml_tensor* q_rope = ac_strip_views(qk_mm->src[1], true);
            if (!kset || kset->op != GGML_OP_SET_ROWS || !kset->src[0] || !kset->src[1] || !kset->src[2]) return hdbg("att_kset", kset, (int)il);
            if (!q_rope || q_rope->op != GGML_OP_ROPE || !q_rope->src[0] || !q_rope->src[1]) return hdbg("att_qr", q_rope, (int)il);
            ly.k_cache = ac_strip_views(kset->src[2], false);
            if (!ac_is_leaf(ly.k_cache)) return hdbg("att_kc", ly.k_cache, (int)il);

            const ggml_tensor* k_rope = ac_strip_views(kset->src[0], true);
            if (!k_rope || k_rope->op != GGML_OP_ROPE || !k_rope->src[0]) return hdbg("att_kr", k_rope, (int)il);
            if (!out.pos_tensor) out.pos_tensor = q_rope->src[1];
            else if (out.pos_tensor != q_rope->src[1]) return hdbg("att_pos_mm", q_rope->src[1], (int)il);

            ly.head_dim = static_cast<uint32_t>(ly.k_cache->ne[0]);
            ly.kv_capacity = static_cast<uint32_t>(ly.k_cache->ne[1]);
            ly.n_kv_heads = static_cast<uint32_t>(ly.k_cache->ne[2]);
            ly.n_heads = static_cast<uint32_t>(q_rope->ne[1]);
            ly.rope.n_dims = ac_op_i32(q_rope, 1);
            ly.rope.mode = ac_op_i32(q_rope, 2);
            ly.rope.no_trunc = ac_op_i32(q_rope, 3);
            ly.rope.n_ctx_orig = ac_op_i32(q_rope, 4);
            ly.rope.freq_base = ac_op_f32(q_rope, 5);
            ly.rope.freq_scale = ac_op_f32(q_rope, 6);
            ly.rope.ext_factor = ac_op_f32(q_rope, 7);
            ly.rope.attn_factor = ac_op_f32(q_rope, 8);
            ly.rope.beta_fast = ac_op_f32(q_rope, 9);
            ly.rope.beta_slow = ac_op_f32(q_rope, 10);

            // Q = MUL(RMS_NORM(wq @ x), attn_temp); K = RMS_NORM(wk @ x); V = wv @ x
            const ggml_tensor* q_mul = ac_strip_views(q_rope->src[0], true);
            if (!q_mul || q_mul->op != GGML_OP_MUL || !q_mul->src[0] || !q_mul->src[1]) return hdbg("att_qmul", q_mul, (int)il);
            const ggml_tensor* q_rn = nullptr;
            if (const ggml_tensor* t1 = ac_extract_1d_leaf(q_mul->src[1])) {
                ly.attn_temp = t1;
                q_rn = ac_strip_views(q_mul->src[0], true);
            } else if (const ggml_tensor* t0 = ac_extract_1d_leaf(q_mul->src[0])) {
                ly.attn_temp = t0;
                q_rn = ac_strip_views(q_mul->src[1], true);
            } else {
                return hdbg("att_temp", q_mul, (int)il);
            }
            if (!q_rn || q_rn->op != GGML_OP_RMS_NORM || !q_rn->src[0]) return hdbg("att_qrn", q_rn, (int)il);
            ly.qk_norm_eps = ac_op_f32(q_rn, 0);
            const ggml_tensor* k_rn = ac_strip_views(k_rope->src[0], true);
            if (!k_rn || k_rn->op != GGML_OP_RMS_NORM || !k_rn->src[0]) return hdbg("att_krn", k_rn, (int)il);
            const ggml_tensor* qx = nullptr;
            const ggml_tensor* kx = nullptr;
            const ggml_tensor* vx = nullptr;
            if (!ac_match_linear(ac_strip_views(q_rn->src[0], true), qx, ly.wq_w, b_unused)) return hdbg("att_wq", q_rn->src[0], (int)il);
            if (!ac_match_linear(ac_strip_views(k_rn->src[0], true), kx, ly.wk_w, b_unused)) return hdbg("att_wk", k_rn->src[0], (int)il);
            if (!ac_match_linear(ac_strip_views(vset->src[0], true), vx, ly.wv_w, b_unused)) return hdbg("att_wv", vset->src[0], (int)il);
        }

        // --- 5b. FFN (Dense SwiGLU or Latent MoE) ---
        const ggml_tensor* ffn_node = sources[2u * il + 2u];
        const ggml_tensor* ffn_mid = nullptr;
        const ggml_tensor* ffn_last_w = nullptr;
        if (!ac_match_linear(ffn_node, ffn_mid, ffn_last_w, b_unused)) return hdbg("ffn_last", ffn_node, (int)il);
        const ggml_tensor* ffn_mid_u = ac_strip_views(ffn_mid, true);

        // Check Dense SwiGLU: MUL(SILU(gate @ x), up @ x)
        if (ffn_mid_u && ffn_mid_u->op == GGML_OP_MUL && ffn_mid_u->src[0] && ffn_mid_u->src[1]) {
            const ggml_tensor* g_in = nullptr;
            const ggml_tensor* u_in = nullptr;
            if (ac_match_unary(ffn_mid_u->src[0], GGML_UNARY_OP_SILU, g_in)) u_in = ffn_mid_u->src[1];
            else if (ac_match_unary(ffn_mid_u->src[1], GGML_UNARY_OP_SILU, g_in)) u_in = ffn_mid_u->src[0];
            if (g_in && u_in) {
                const ggml_tensor* gx = nullptr;
                const ggml_tensor* ux = nullptr;
                if (ac_match_linear(g_in, gx, ly.ffn_gate_w, b_unused) &&
                    ac_match_linear(u_in, ux, ly.ffn_up_w, b_unused)) {
                    ly.is_moe = false;
                    ly.ffn_down_w = ffn_last_w;
                    ly.dense_ffn_size = static_cast<uint32_t>(ly.ffn_gate_w->ne[1]);
                    const ggml_tensor* dummy_x = nullptr;
                    bool f_ln = false;
                    if (!ac_match_norm(gx, dummy_x, ly.ffn_norm_w, b_unused, ly.ffn_norm_eps, f_ln) || f_ln) {
                        return hdbg("dense_fnorm", gx, (int)il);
                    }
                    continue;
                }
            }
        }

        // Otherwise match Latent MoE: latent_up @ sum_k(w_k * MUL_MAT_ID(down_exps, MUL(SILU(gate_exps), up_exps), ids))
        ly.is_moe = true;
        ly.latent_up_w = ffn_last_w;
        ly.latent_dim = static_cast<uint32_t>(ly.latent_up_w->ne[0]);
        if ((ly.latent_dim % 64u) != 0) return hdbg("moe_lat", ly.latent_up_w, (int)il);

        // Walk combine (ADD chain or SUM_ROWS over weighted MUL_MAT_ID output)
        const ggml_tensor* wmul = ffn_mid_u;
        while (wmul && (wmul->op == GGML_OP_ADD || wmul->op == GGML_OP_SUM_ROWS) && wmul->src[0]) {
            wmul = ac_strip_views(wmul->src[0], true);
        }
        if (!wmul || wmul->op != GGML_OP_MUL || !wmul->src[0] || !wmul->src[1]) return hdbg("moe_wmul", wmul, (int)il);
        const ggml_tensor* down_id = ac_strip_views(wmul->src[0], true);
        const ggml_tensor* route_w_node = ac_strip_views(wmul->src[1], true);
        if (!down_id || down_id->op != GGML_OP_MUL_MAT_ID) {
            down_id = ac_strip_views(wmul->src[1], true);
            route_w_node = ac_strip_views(wmul->src[0], true);
        }
        if (!down_id || down_id->op != GGML_OP_MUL_MAT_ID || !down_id->src[0] || !down_id->src[1] || !down_id->src[2]) {
            return hdbg("moe_down_id", down_id, (int)il);
        }
        ly.down_exps_w = ac_strip_views(down_id->src[0], true);
        if (!ac_is_leaf(ly.down_exps_w)) return hdbg("moe_dw", ly.down_exps_w, (int)il);
        ly.exp_ffn_size = static_cast<uint32_t>(ly.down_exps_w->ne[0]);
        ly.n_experts = static_cast<uint32_t>(ly.down_exps_w->ne[2]);
        ly.top_k = static_cast<uint32_t>(down_id->ne[1]);
        if ((ly.exp_ffn_size % 64u) != 0 || ly.top_k == 0 || ly.top_k > 8u) return hdbg("moe_dims", ly.down_exps_w, (int)il);

        // Match expert SwiGLU: MUL(SILU(MUL_MAT_ID(gate_exps)), MUL_MAT_ID(up_exps))
        const ggml_tensor* emul = ac_strip_views(down_id->src[1], true);
        if (!emul || emul->op != GGML_OP_MUL || !emul->src[0] || !emul->src[1]) return hdbg("moe_emul", emul, (int)il);
        const ggml_tensor* eg_in = nullptr;
        const ggml_tensor* eu_in = nullptr;
        if (ac_match_unary(emul->src[0], GGML_UNARY_OP_SILU, eg_in)) eu_in = emul->src[1];
        else if (ac_match_unary(emul->src[1], GGML_UNARY_OP_SILU, eg_in)) eu_in = emul->src[0];
        else return hdbg("moe_esilu", emul, (int)il);
        const ggml_tensor* gate_id = ac_strip_views(eg_in, true);
        const ggml_tensor* up_id = ac_strip_views(eu_in, true);
        if (!gate_id || gate_id->op != GGML_OP_MUL_MAT_ID || !gate_id->src[0] || !gate_id->src[1]) return hdbg("moe_gid", gate_id, (int)il);
        if (!up_id || up_id->op != GGML_OP_MUL_MAT_ID || !up_id->src[0]) return hdbg("moe_uid", up_id, (int)il);
        ly.gate_exps_w = ac_strip_views(gate_id->src[0], true);
        ly.up_exps_w = ac_strip_views(up_id->src[0], true);
        if (!ac_is_leaf(ly.gate_exps_w) || !ac_is_leaf(ly.up_exps_w)) return hdbg("moe_guw", ly.gate_exps_w, (int)il);

        // Latent down linear & ffn_norm
        const ggml_tensor* lat_in = nullptr;
        if (!ac_match_linear(ac_strip_views(gate_id->src[1], true), lat_in, ly.latent_down_w, b_unused)) return hdbg("moe_latdn", gate_id->src[1], (int)il);
        const ggml_tensor* dummy_x = nullptr;
        bool f_ln = false;
        if (!ac_match_norm(lat_in, dummy_x, ly.ffn_norm_w, b_unused, ly.ffn_norm_eps, f_ln) || f_ln) return hdbg("moe_fnorm", lat_in, (int)il);

        // Trace routing ids -> ARGSORT_TOP_K([ADD(]MUL_MAT(router_w, RMS_NORM(x)*router_norm_w)[, bias)])
        const ggml_tensor* ids_n = ac_strip_views(down_id->src[2], true);
        if (!ids_n || (ids_n->op != GGML_OP_ARGSORT && ids_n->op != GGML_OP_TOP_K) || !ids_n->src[0]) return hdbg("moe_ids", ids_n, (int)il);
        const ggml_tensor* sel_n = ac_strip_views(ids_n->src[0], true);
        if (sel_n && sel_n->op == GGML_OP_ADD && sel_n->src[0] && sel_n->src[1]) {
            if (const ggml_tensor* rb1 = ac_extract_1d_leaf(sel_n->src[1])) {
                ly.router_bias = rb1;
                sel_n = ac_strip_views(sel_n->src[0], true);
            } else if (const ggml_tensor* rb0 = ac_extract_1d_leaf(sel_n->src[0])) {
                ly.router_bias = rb0;
                sel_n = ac_strip_views(sel_n->src[1], true);
            }
        }
        const ggml_tensor* r_in = nullptr;
        if (!ac_match_linear(sel_n, r_in, ly.router_w, b_unused)) return hdbg("moe_rlin", sel_n, (int)il);
        bool r_ln = false;
        if (!ac_match_norm(r_in, dummy_x, ly.router_norm_w, b_unused, ly.router_norm_eps, r_ln) || r_ln) return hdbg("moe_rnorm", r_in, (int)il);
        (void)route_w_node;
    }

    uint64_t h = 0x48594247444E3031ULL;
    h = mix_hash(h, (static_cast<uint64_t>(out.H) << 32) | out.out_vocab_total);
    h = mix_hash(h, (static_cast<uint64_t>(out.layers.size()) << 32) | out.n_queries);
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.output_w->data));
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.attnres_q_w->data));
    out.slab_hash = h;
    return true;
}

bool try_execute_audio_hybrid_gdn_moe(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    MatchedAudioHybridGraph g;
    if (!match_audio_hybrid_gdn_moe_graph(cgraph, g)) return false;
    auto hfail = [&](const char*) -> bool { return false; };

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;

    ggml_backend_buffer_t w_ggml_buf = g.output_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return false;

    // Collect MoE expert buffer (may be same as wbuf or a separate BufferContext)
    ggml_backend_buffer_t moe_ggml_buf = nullptr;
    BufferContext* moe_wbuf = nullptr;
    uint32_t n_gdn = 0, n_attn = 0;
    uint32_t gdn_heads = 0, gdn_head_dim = 0;
    uint32_t n_kv_heads = 0, attn_head_dim = 0, kv_cap = 0;
    const ggml_tensor* first_gdn_state = nullptr;
    const ggml_tensor* first_k_cache = nullptr;
    uint32_t max_experts = 0;

    for (const auto& ly : g.layers) {
        if (ly.is_gdn) {
            if (!first_gdn_state) {
                first_gdn_state = ly.gdn_state_tensor;
                gdn_heads = ly.gdn_heads;
                gdn_head_dim = ly.gdn_head_dim;
            }
            if ((gdn_heads % rt->num_cores()) != 0 || gdn_head_dim != ly.gdn_head_dim) return false;
            n_gdn++;
        } else {
            if (!first_k_cache) {
                first_k_cache = ly.k_cache;
                n_kv_heads = ly.n_kv_heads;
                attn_head_dim = ly.head_dim;
                kv_cap = ly.kv_capacity;
            }
            if ((n_kv_heads % rt->num_cores()) != 0) return false;
            n_attn++;
        }
        if (ly.is_moe) {
            max_experts = std::max(max_experts, ly.n_experts);
            if (!moe_ggml_buf) {
                moe_ggml_buf = ly.gate_exps_w->buffer;
                moe_wbuf = find_buffer(moe_ggml_buf);
                if (!moe_wbuf) return false;
            } else if (ly.gate_exps_w->buffer != moe_ggml_buf ||
                       ly.up_exps_w->buffer != moe_ggml_buf ||
                       ly.down_exps_w->buffer != moe_ggml_buf) {
                return false;
            }
            // Verify all 3 expert banks have moe_sliced layout ready for on-chip GDMA_gather
            std::lock_guard<std::mutex> lk(moe_wbuf->mu);
            for (const ggml_tensor* et : {ly.gate_exps_w, ly.up_exps_w, ly.down_exps_w}) {
                auto rit = moe_wbuf->repacked_map.find(moe_wbuf->offset_of(et));
                if (rit == moe_wbuf->repacked_map.end() || !rit->second.moe_sliced.enabled()) {
                    return hfail("moe_sliced");
                }
            }
        }
    }

    const uint32_t H = g.H;
    const uint32_t Q_pad = align_up_u32(g.n_queries, 16u);
    const uint32_t out_pad = align_up_u32(g.out_vocab_total, 16u);
    const bool mmap = ctx.opt_mmap_ion;

    // 1. Read pos and kv_slot for this decode step
    int32_t pos = 0;
    if (g.pos_tensor) {
        const auto pv = fetch_tensor_i64_flat(g.pos_tensor);
        if (pv.empty()) return false;
        pos = static_cast<int32_t>(pv[0]);
    }
    int32_t kv_slot = pos;
    if (g.kv_rows_tensor && kv_cap > 0) {
        const auto kvv = fetch_tensor_i64_flat(g.kv_rows_tensor);
        if (!kvv.empty()) kv_slot = static_cast<int32_t>(kvv[0] % static_cast<int64_t>(kv_cap));
    }
    if (kv_slot < 0 || (kv_cap > 0 && static_cast<uint32_t>(kv_slot) >= kv_cap)) return false;
    const uint32_t kv_bucket = align_up_u32(static_cast<uint32_t>(kv_slot + 1), 64u);

    // 2. Ensure AudioHybridModelSlab (packed dense/DQ2 weights + 1D F32 params + RoPE table)
    auto& cs = get_conformer_state(ctx);
    const uint64_t slab_key = mix_hash(g.slab_hash, wbuf->base_addr);
    auto sit = cs.audio_hybrid_slabs.find(slab_key);
    if (sit == cs.audio_hybrid_slabs.end()) {
        AudioHybridModelSlab slab;
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.push_back({g.attnres_q_w, Q_pad});
        wreqs.push_back({g.output_w, out_pad});
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.wo_w, 0u});
            if (ly.is_gdn) {
                wreqs.push_back({ly.gdn_in_w, align_up_u32(static_cast<uint32_t>(ly.gdn_in_w->ne[1]), 16u)});
            } else {
                wreqs.push_back({ly.attn_gate_w, 0u});
                wreqs.push_back({ly.wq_w, 0u});
                wreqs.push_back({ly.wk_w, 0u});
                wreqs.push_back({ly.wv_w, 0u});
            }
            if (ly.is_moe) {
                wreqs.push_back({ly.router_w, 0u});
                wreqs.push_back({ly.latent_down_w, 0u});
                wreqs.push_back({ly.latent_up_w, 0u});
            } else {
                wreqs.push_back({ly.ffn_gate_w, 0u});
                wreqs.push_back({ly.ffn_up_w, 0u});
                wreqs.push_back({ly.ffn_down_w, 0u});
            }
        }
        // Check if any weight is in wbuf->repacked_map with non-16-aligned N (e.g. gdn_in N=2056)
        std::vector<std::pair<const ggml_tensor*, uint32_t>> slab_reqs;
        std::vector<std::pair<uint64_t, WhisperPackedMat>> direct_mats;
        for (const auto& [wt, npad] : wreqs) {
            if (!wt) continue;
            if (wt->buffer != w_ggml_buf) return false;
            const uint32_t wN = static_cast<uint32_t>(wt->ne[1]);
            const uint32_t wK = static_cast<uint32_t>(wt->ne[0]);
            const uint32_t eff_pad = (npad >= wN && npad > 0) ? npad : align_up_u32(wN, 16u);
            bool hit = false;
            {
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto rit = wbuf->repacked_map.find(wbuf->offset_of(wt));
                if (rit != wbuf->repacked_map.end() && rit->second.orig_type == wt->type &&
                    rit->second.K == wK && rit->second.N == wN && rit->second.E == 1u) {
                    const auto& m = rit->second;
                    WhisperPackedMat dm;
                    dm.is_dq2 = true;
                    dm.weight_tag = kTagLayerWeights;
                    dm.K = m.K;
                    dm.N_orig = m.N;
                    dm.N_pad = m.N;
                    dm.weight_bits = m.weight_bits;
                    dm.group_size = m.group_size;
                    dm.sym_zp_bf16 = m.sym_zp_bf16;
                    dm.w_offset = m.w_offset;
                    dm.w_hi_offset = (m.weight_bits == 5u || m.weight_bits == 6u)
                                         ? (m.w_offset + static_cast<uint64_t>(m.N) * (m.K / 2u))
                                         : 0ULL;
                    dm.q_offset = m.q_offset;
                    const uint64_t dkey = wbuf->offset_of(wt) ^ (static_cast<uint64_t>(eff_pad) << 40);
                    direct_mats.push_back({dkey, dm});
                    hit = true;
                }
            }
            if (!hit) slab_reqs.push_back({wt, eff_pad});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, slab_reqs, slab_key, slab.wslab)) {
            return false;
        }
        for (const auto& [dk, dm] : direct_mats) {
            slab.wslab.entries[dk] = dm;
        }

        // Pack 1D F32 params + iota_u32 + transposed gdn_conv + neg_a into params_ion
        struct Blob { uint64_t off = 0; std::vector<uint8_t> bytes; };
        std::vector<Blob> blobs;
        uint64_t pcur = 0;
        auto stage_raw = [&](const void* d, size_t nbytes) -> uint64_t {
            pcur = align_up_sz(static_cast<size_t>(pcur), 256u);
            const uint64_t off = pcur;
            Blob b;
            b.off = off;
            b.bytes.resize(nbytes);
            std::memcpy(b.bytes.data(), d, nbytes);
            blobs.push_back(std::move(b));
            pcur += nbytes;
            return off;
        };
        auto stage_f32_t = [&](const ggml_tensor* t) -> uint64_t {
            if (!t) return 0ULL;
            auto v = fetch_tensor_as_f32_flat(t);
            return stage_raw(v.data(), v.size() * sizeof(float));
        };

        if (max_experts > 0) {
            std::vector<uint32_t> iota(max_experts);
            for (uint32_t e = 0; e < max_experts; ++e) iota[e] = e;
            slab.off_iota_u32 = stage_raw(iota.data(), iota.size() * sizeof(uint32_t));
        }
        slab.off_out_norm_w = stage_f32_t(g.output_norm_w);
        slab.layer_offs.resize(g.layers.size());
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto& lo = slab.layer_offs[il];
            lo.attn_nw = stage_f32_t(ly.attn_norm_w);
            lo.ffn_nw = stage_f32_t(ly.ffn_norm_w);
            if (ly.is_gdn) {
                // Transpose gdn_conv_w [conv_dim, 4] -> time-major [4, conv_dim] FP32
                const uint32_t conv_dim = 3u * ly.gdn_heads * ly.gdn_head_dim;
                auto cw_raw = fetch_tensor_as_f32_flat(ly.gdn_conv_w);
                auto cw_tm = pack_dw_conv1d_weight_kc_to_time_major(cw_raw.data(), 4u, conv_dim);
                lo.gdn_conv_w = stage_raw(cw_tm.data(), cw_tm.size() * sizeof(float));
                // Precompute neg_a = -exp(A_log)
                auto alog = fetch_tensor_as_f32_flat(ly.gdn_a_log);
                for (float& v : alog) v = -std::exp(v);
                lo.gdn_neg_a = stage_raw(alog.data(), alog.size() * sizeof(float));
                lo.gdn_dt = stage_f32_t(ly.gdn_dt_bias);
                lo.gdn_norm = stage_f32_t(ly.gdn_norm_w);
            } else {
                lo.attn_temp = stage_f32_t(ly.attn_temp);
                if (!slab.has_rope_table) {
                    build_rope_freq_table(ly.rope, nullptr, ly.head_dim, slab.rope_table);
                    slab.has_rope_table = true;
                }
            }
            if (ly.is_moe) {
                lo.router_nw = stage_f32_t(ly.router_norm_w);
                lo.router_bias = stage_f32_t(ly.router_bias);
            }
        }
        pcur = align_up_sz(static_cast<size_t>(std::max<uint64_t>(pcur, 4096ULL)), 4096u);
        slab.params_ion = rt->alloc_ion(static_cast<size_t>(pcur));
        for (const auto& b : blobs) {
            slab.params_ion.upload(b.bytes.data(), b.bytes.size(), b.off);
        }
        sit = cs.audio_hybrid_slabs.emplace(slab_key, std::move(slab)).first;
    }
    auto& slab = sit->second;

    // 3. Ensure persistent device-resident GDN + KV state shadow
    const uint32_t conv_dim = 3u * gdn_heads * gdn_head_dim;
    const uint32_t need_max_seq = align_up_u32(std::max(kv_bucket, 512u), 64u);
    const uint64_t sh_key = mix_hash(reinterpret_cast<uintptr_t>(first_gdn_state ? first_gdn_state->data : nullptr),
                                     reinterpret_cast<uintptr_t>(first_k_cache ? first_k_cache->data : nullptr));
    auto& sh = cs.audio_hybrid_shadows[sh_key];
    if (!sh.valid || sh.n_gdn != n_gdn || sh.n_attn != n_attn || sh.max_seq < need_max_seq) {
        rt->sync_if_inflight();
        sh.ggml_gdn0_data = first_gdn_state ? first_gdn_state->data : nullptr;
        sh.ggml_k0_data = first_k_cache ? first_k_cache->data : nullptr;
        sh.n_gdn = n_gdn;
        sh.n_attn = n_attn;
        sh.conv_dim = conv_dim;
        sh.gdn_heads = gdn_heads;
        sh.gdn_head_dim = gdn_head_dim;
        sh.n_kv_heads = n_kv_heads;
        sh.attn_head_dim = attn_head_dim;
        sh.max_seq = need_max_seq;
        sh.gdn_conv_stride = align_up_sz(static_cast<size_t>(4u) * conv_dim * sizeof(float), 4096u);
        sh.gdn_rec_stride = align_up_sz(static_cast<size_t>(gdn_heads) * gdn_head_dim * gdn_head_dim * sizeof(float), 4096u);
        sh.kv_half_bytes = align_up_sz(static_cast<size_t>(n_kv_heads) * need_max_seq * attn_head_dim * sizeof(uint16_t), 4096u);
        sh.kv_layer_stride = 2ULL * sh.kv_half_bytes;
        auto alloc_zero_ion = [&](size_t bytes) {
            IonBuffer b = rt->alloc_ion(std::max<size_t>(bytes, 4096u));
            uint8_t* mp = mmap ? static_cast<uint8_t*>(b.map()) : nullptr;
            if (mp) {
                std::memset(mp, 0, b.size());
                b.flush(0, b.size());
            } else {
                std::vector<uint8_t> z(std::min<size_t>(b.size(), 4u * 1024u * 1024u), 0u);
                for (size_t off = 0; off < b.size(); off += z.size()) {
                    b.upload(z.data(), std::min(z.size(), b.size() - off), off);
                }
            }
            return b;
        };
        sh.gdn_conv_ion = alloc_zero_ion(static_cast<size_t>(n_gdn) * sh.gdn_conv_stride);
        sh.gdn_rec_ion = alloc_zero_ion(static_cast<size_t>(n_gdn) * sh.gdn_rec_stride);
        sh.kv_ion = alloc_zero_ion(static_cast<size_t>(n_attn) * sh.kv_layer_stride);
        sh.last_pos = -1;
        sh.valid = true;
    }

    // Sync GDN states + KV prefix from GGML state tensors whenever starting a new sequence (pos != last_pos + 1)
    if (sh.last_pos < 0 || pos != sh.last_pos + 1) {
        uint32_t gi = 0, ai = 0;
        for (const auto& ly : g.layers) {
            if (ly.is_gdn) {
                // Sync gdn_history [3, conv_dim] -> conv_state rows [1..3, conv_dim]
                auto hist = fetch_tensor_as_f32_flat(ly.gdn_history_tensor);
                std::vector<float> cs_buf(4u * conv_dim, 0.0f);
                for (uint32_t ch = 0; ch < conv_dim; ++ch) {
                    cs_buf[1u * conv_dim + ch] = hist[static_cast<size_t>(ch) * 3u + 0u];
                    cs_buf[2u * conv_dim + ch] = hist[static_cast<size_t>(ch) * 3u + 1u];
                    cs_buf[3u * conv_dim + ch] = hist[static_cast<size_t>(ch) * 3u + 2u];
                }
                sh.gdn_conv_ion.upload(cs_buf.data(), cs_buf.size() * sizeof(float), gi * sh.gdn_conv_stride);
                // Sync gdn_state [gdn_heads * D * D] FP32 directly (identical S_T[v, k] layout!)
                auto st_f = fetch_tensor_as_f32_flat(ly.gdn_state_tensor);
                sh.gdn_rec_ion.upload(st_f.data(), st_f.size() * sizeof(float), gi * sh.gdn_rec_stride);
                gi++;
            } else {
                // Sync head-major GGML KV cache [head_dim, kv_capacity, n_kv_heads] -> sh.kv_ion BF16
                if (kv_slot > 0) {
                    const uint32_t prefix = static_cast<uint32_t>(kv_slot);
                    auto upload_hm = [&](const ggml_tensor* ct, bool is_v) {
                        const uint64_t kv_base = static_cast<uint64_t>(ai) * sh.kv_layer_stride +
                                                 (is_v ? sh.kv_half_bytes : 0ULL);
                        BufferContext* cb = (ct->buffer && !ggml_backend_buffer_is_host(ct->buffer))
                                                ? find_buffer(ct->buffer)
                                                : nullptr;
                        std::vector<float> ftmp(static_cast<size_t>(prefix) * attn_head_dim);
                        std::vector<uint16_t> btmp(ftmp.size());
                        for (uint32_t h = 0; h < n_kv_heads; ++h) {
                            const size_t src_off = static_cast<size_t>(h) * ly.kv_capacity * attn_head_dim * sizeof(float);
                            const size_t nbytes = ftmp.size() * sizeof(float);
                            if (cb) cb->read_raw(cb->offset_of(ct) + src_off, ftmp.data(), nbytes);
                            else if (ct->data) std::memcpy(ftmp.data(), reinterpret_cast<const uint8_t*>(ct->data) + src_off, nbytes);
                            f32_to_bf16_vec(ftmp.data(), btmp.data(), ftmp.size());
                            const uint64_t dst_off = kv_base + static_cast<uint64_t>(h) * sh.max_seq * attn_head_dim * 2ULL;
                            sh.kv_ion.upload(btmp.data(), btmp.size() * sizeof(uint16_t), dst_off);
                        }
                    };
                    upload_hm(ly.k_cache, false);
                    upload_hm(ly.v_cache, true);
                }
                ai++;
            }
        }
    }

    // 4. Lookup or compile 1-Launch StaticProgram for (slab_key, kv_bucket, sub256, max_seq, topology)
    const uint16_t sub256 = (attn_head_dim > 0)
                                ? static_cast<uint16_t>((static_cast<uint64_t>(kv_slot) * attn_head_dim * 2ULL) & 255ULL)
                                : 0u;
    uint64_t pkey = mix_hash(slab_key, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());
    pkey = mix_hash(pkey, (static_cast<uint64_t>(kv_bucket) << 32) | sh.max_seq);
    pkey = mix_hash(pkey, sub256);

    auto pit = cs.audio_hybrid_progs.find(pkey);
    if (pit == cs.audio_hybrid_progs.end()) {
        if (cs.audio_hybrid_progs.size() >= 32u && !cs.audio_hybrid_prog_lru.empty()) {
            rt->sync_if_inflight();
            cs.audio_hybrid_progs.erase(cs.audio_hybrid_prog_lru.front());
            cs.audio_hybrid_prog_lru.pop_front();
        }

        AudioHybridProg prog;
        prog.kv_bucket = kv_bucket;
        prog.out_pad = out_pad;

        uint32_t max_dense_ffn = 0, max_latent = 0, max_exp_ffn = 0, max_q_dim = 0, max_gdn_in = 0;
        for (const auto& ly : g.layers) {
            if (ly.is_gdn) {
                max_gdn_in = std::max(max_gdn_in, align_up_u32(static_cast<uint32_t>(ly.gdn_in_w->ne[1]), 16u));
            } else {
                max_q_dim = std::max(max_q_dim, ly.n_heads * ly.head_dim);
            }
            if (ly.is_moe) {
                max_latent = std::max(max_latent, ly.latent_dim);
                max_exp_ffn = std::max(max_exp_ffn, ly.exp_ffn_size);
            } else {
                max_dense_ffn = std::max(max_dense_ffn, ly.dense_ffn_size);
            }
        }

        uint64_t act_cur = 0;
        auto alloc_b = [&](size_t bytes) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(std::max<size_t>(bytes, 4096u), 4096u);
            return off;
        };
        const uint64_t src_stride = align_up_sz(static_cast<size_t>(H) * 2u, 256u);
        const uint64_t sc_stride = align_up_sz(static_cast<size_t>(Q_pad) * 2u, 256u);
        const uint64_t off_in_raw = alloc_b(static_cast<size_t>(H) * 2u);
        const uint64_t off_sources = alloc_b(static_cast<size_t>(g.n_queries) * src_stride);
        const uint64_t off_scores = alloc_b(static_cast<size_t>(g.n_queries) * sc_stride);
        const uint64_t off_mixed = alloc_b(static_cast<size_t>(H) * 2u);
        const uint64_t off_norm = alloc_b(static_cast<size_t>(H) * 2u);
        const uint64_t off_gdn_in = alloc_b(static_cast<size_t>(std::max(max_gdn_in, 64u)) * 2u);
        const uint64_t off_gdn_conv_buf = alloc_b(static_cast<size_t>(4u * std::max(conv_dim, 64u)) * 2u);
        const uint64_t off_gdn_qkv_act = alloc_b(static_cast<size_t>(std::max(conv_dim, 64u)) * 4u);
        const uint64_t off_gdn_gb = alloc_b(static_cast<size_t>(2u * std::max(gdn_heads, 4u)) * 4u);
        const uint64_t off_gdn_o = alloc_b(static_cast<size_t>(std::max(gdn_heads * gdn_head_dim, 64u)) * 4u);
        const uint64_t off_gdn_out = alloc_b(static_cast<size_t>(std::max(gdn_heads * gdn_head_dim, 64u)) * 2u);
        const uint64_t off_q = alloc_b(static_cast<size_t>(std::max(max_q_dim, 64u)) * 2u);
        const uint64_t off_k = alloc_b(static_cast<size_t>(std::max(n_kv_heads * attn_head_dim, 64u)) * 2u);
        const uint64_t off_v = alloc_b(static_cast<size_t>(std::max(n_kv_heads * attn_head_dim, 64u)) * 2u);
        const uint64_t off_agate = alloc_b(256u);
        const uint64_t off_aout = alloc_b(static_cast<size_t>(std::max(max_q_dim, 64u)) * 2u);
        const uint64_t off_dense_gate = alloc_b(static_cast<size_t>(std::max(max_dense_ffn, 64u)) * 2u);
        const uint64_t off_dense_up = alloc_b(static_cast<size_t>(std::max(max_dense_ffn, 64u)) * 2u);
        const uint64_t off_router_norm = alloc_b(static_cast<size_t>(H) * 2u);
        const uint64_t off_router_scores = alloc_b(static_cast<size_t>(std::max(max_experts, 64u)) * 4u);
        const uint64_t off_top_idx_eu = alloc_b(256u);
        const uint64_t off_top_w_eu = alloc_b(256u);
        const uint64_t off_latent = alloc_b(static_cast<size_t>(std::max(max_latent, 64u)) * 2u);
        const uint64_t off_moe_swiglu = alloc_b(static_cast<size_t>(std::max(max_exp_ffn, 64u)) * 2u);
        const uint64_t off_moe_out = alloc_b(static_cast<size_t>(std::max(max_latent, 64u)) * 2u);
        const uint64_t off_logits = alloc_b(static_cast<size_t>(out_pad) * 2u);

        prog.off_in_raw = off_in_raw;
        prog.off_logits_out = off_logits;
        prog.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));
        if (mmap) prog.act_ion.map();

        uint64_t dyn_cur = 0;
        prog.off_rope_cos = dyn_cur;
        dyn_cur += 4096ULL;
        prog.off_rope_sin = dyn_cur;
        dyn_cur += 4096ULL;
        prog.off_attn_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(kv_bucket) * sizeof(float), 4096u);
        prog.dyn_ion = rt->alloc_ion(static_cast<size_t>(dyn_cur));
        if (mmap) prog.dyn_ion.map();

        constexpr uint8_t kTagAct = 4u;
        constexpr uint8_t kTagKvRead = 5u;
        constexpr uint8_t kTagKvWrite = 7u;
        constexpr uint8_t kTagDyn = 10u;
        constexpr uint8_t kTagGdnConv = 14u;
        constexpr uint8_t kTagGdnRec = 15u;
        constexpr uint8_t kTagMoEExps = 18u;
        constexpr uint8_t kTagParams = 19u;
        const uint8_t moe_tag = (moe_ggml_buf == w_ggml_buf) ? kTagLayerWeights : kTagMoEExps;

        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());

        auto emit_hyb_lin = [&](uint64_t in_off, uint64_t out_off, const ggml_tensor* wt, uint32_t n_pad_req = 0u) {
            const auto& mat = find_whisper_mat(slab.wslab, wbuf, wt, n_pad_req);
            if (mat.is_dq2) {
                Dq2MatMulConfig mm;
                mm.M = 1u;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.group_size = mat.group_size;
                mm.weight_bits = mat.weight_bits;
                mm.weight_signed = false;
                mm.sym_zp_bf16 = mat.sym_zp_bf16;
                mm.tag_input = kTagAct;
                mm.offset_input = in_off;
                mm.tag_output = kTagAct;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.offset_weight_hi = mat.w_hi_offset;
                mm.tag_scale_zp = mat.weight_tag;
                mm.offset_scale_zp = mat.q_offset;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
            } else {
                Bf16MatMulConfig mm;
                mm.M = 1u;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.tag_input = kTagAct;
                mm.offset_input = in_off;
                mm.tag_output = kTagAct;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
            }
            cmd.emit_all_cores_barrier(take_msg());
        };

        auto emit_hyb_rmsnorm = [&](uint32_t M_rows, uint32_t dim, uint64_t in_off, uint64_t out_off,
                                    uint64_t w_off, bool has_w, float eps) {
            RmsNormConfig rn;
            rn.M = M_rows;
            rn.hidden = dim;
            rn.eps = eps;
            rn.has_weight = has_w;
            rn.tag_input = kTagAct;
            rn.offset_input = in_off;
            rn.tag_weight = kTagParams;
            rn.offset_weight = w_off;
            rn.tag_output = kTagAct;
            rn.offset_output = out_off;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, rn);
        };

        // Helper: score source[slot] -> scores[slot], then mix sources[0..slot] for query_idx=slot -> off_mixed
        auto emit_attnres_route = [&](uint32_t slot) {
            const uint64_t src_off = off_sources + static_cast<uint64_t>(slot) * src_stride;
            const uint64_t sc_off = off_scores + static_cast<uint64_t>(slot) * sc_stride;
            // score = attnres_q @ unweighted_rmsnorm(source[slot])
            emit_hyb_rmsnorm(1u, H, src_off, off_norm, 0ULL, false, g.rms_eps);
            emit_hyb_lin(off_norm, sc_off, g.attnres_q_w, Q_pad);
            if (slot == 0u) {
                emit_copy_2d_bf16_4core(cmd, 1u, H, kTagAct, src_off, H, 0u, kTagAct, off_mixed, H, 0u, take_msg());
            } else {
                AttnResMixConfig am;
                am.M = 1u;
                am.H = H;
                am.n_sources = slot + 1u;
                am.n_queries = Q_pad;
                am.query_idx = slot;
                am.tag_act = kTagAct;
                am.offset_scores_base = off_scores;
                am.scores_src_stride = sc_stride;
                am.offset_sources_base = off_sources;
                am.sources_src_stride = src_stride;
                am.offset_out = off_mixed;
                am.emit_end_barrier = true;
                am.barrier_msg_id = take_msg();
                emit_attnres_mix_4core(cmd, am);
            }
        };

        // Initial embed: sources[0] = unweighted_rmsnorm(in_raw)
        emit_hyb_rmsnorm(1u, H, off_in_raw, off_sources, 0ULL, false, g.rms_eps);

        uint32_t gdn_idx = 0, attn_idx = 0;
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            const auto& lo = slab.layer_offs[il];

            // --- Mixer ---
            const uint32_t q_mix = static_cast<uint32_t>(2u * il);
            emit_attnres_route(q_mix);
            emit_hyb_rmsnorm(1u, H, off_mixed, off_norm, lo.attn_nw, true, ly.attn_norm_eps);

            const uint64_t mix_dst_off = off_sources + static_cast<uint64_t>(2u * il + 1u) * src_stride;
            if (ly.is_gdn) {
                const uint32_t gdn_in_pad = align_up_u32(static_cast<uint32_t>(ly.gdn_in_w->ne[1]), 16u);
                emit_hyb_lin(off_norm, off_gdn_in, ly.gdn_in_w, gdn_in_pad);
                const uint32_t vd = ly.gdn_heads * ly.gdn_head_dim;
                const uint32_t cd = 3u * vd;
                GdnCoreConfig gc;
                gc.M = 1u;
                gc.num_k_heads = ly.gdn_heads;
                gc.num_v_heads = ly.gdn_heads;
                gc.head_dim = ly.gdn_head_dim;
                gc.conv_kernel = 4u;
                gc.rms_eps = ly.gdn_norm_eps;
                gc.tag_act = kTagAct;
                gc.offset_qkv = off_gdn_in;
                gc.offset_z = off_gdn_in + static_cast<uint64_t>(cd) * 2ULL;
                gc.offset_alpha = off_gdn_in + static_cast<uint64_t>(cd + vd) * 2ULL;
                gc.offset_beta = off_gdn_in + static_cast<uint64_t>(cd + vd + ly.gdn_heads) * 2ULL;
                gc.offset_conv_buf = off_gdn_conv_buf;
                gc.offset_qkv_act = off_gdn_qkv_act;
                gc.offset_gb_buf = off_gdn_gb;
                gc.offset_o_buf = off_gdn_o;
                gc.offset_out = off_gdn_out;
                gc.tag_weights = kTagParams;
                gc.offset_conv_w = lo.gdn_conv_w;
                gc.offset_neg_a = lo.gdn_neg_a;
                gc.offset_dt_bias = lo.gdn_dt;
                gc.offset_ssm_norm = lo.gdn_norm;
                gc.tag_conv_state = kTagGdnConv;
                gc.tag_rec_state = kTagGdnRec;
                gc.offset_conv_state = static_cast<uint64_t>(gdn_idx) * sh.gdn_conv_stride;
                gc.offset_rec_state = static_cast<uint64_t>(gdn_idx) * sh.gdn_rec_stride;
                gc.use_chunkwise_wy = false;
                gc.emit_end_barrier = true;
                gc.barrier_msg_id = take_msg();
                emit_gdn_core_4core(cmd, gc);
                emit_hyb_lin(off_gdn_out, mix_dst_off, ly.wo_w);
                gdn_idx++;
            } else {
                // Global Attention: attn_gate, Q, K, V
                emit_hyb_lin(off_norm, off_agate, ly.attn_gate_w);
                emit_hyb_lin(off_norm, off_q, ly.wq_w);
                emit_hyb_lin(off_norm, off_k, ly.wk_w);
                emit_hyb_lin(off_norm, off_v, ly.wv_w);
                // Q = RMSNorm(Q) * attn_temp[h]; K = RMSNorm(K)
                emit_hyb_rmsnorm(ly.n_heads, ly.head_dim, off_q, off_q, 0ULL, false, ly.qk_norm_eps);
                {
                    RowScaleMaskConfig rs;
                    rs.rows = ly.n_heads;
                    rs.cols = ly.head_dim;
                    rs.tag_in = kTagAct;
                    rs.tag_out = kTagAct;
                    rs.offset_in = off_q;
                    rs.offset_out = off_q;
                    rs.tag_mask = kTagParams;
                    rs.offset_mask = lo.attn_temp;
                    rs.emit_end_barrier = true;
                    rs.barrier_msg_id = take_msg();
                    emit_row_scale_mask_4core(cmd, rs);
                }
                emit_hyb_rmsnorm(ly.n_kv_heads, ly.head_dim, off_k, off_k, 0ULL, false, ly.qk_norm_eps);

                GqaAttentionConfig ga;
                ga.M = 1u;
                ga.kv_bucket = kv_bucket;
                ga.max_seq = sh.max_seq;
                ga.n_heads = ly.n_heads;
                ga.n_kv_heads = ly.n_kv_heads;
                ga.head_dim = ly.head_dim;
                ga.rotary_dim = static_cast<uint32_t>(ly.rope.n_dims);
                ga.has_rope = true;
                ga.rope_interleaved = (ly.rope.mode == GGML_ROPE_TYPE_NORMAL);
                ga.attn_scale = ly.attn_scale;
                ga.has_qk_norm = false;
                ga.attn_output_gate = true;
                ga.attn_output_gate_separate = true;
                ga.attn_output_gate_per_head = true;
                ga.offset_attn_gate = off_agate;
                ga.tag_q = kTagAct;
                ga.tag_k = kTagAct;
                ga.tag_v = kTagAct;
                ga.tag_out = kTagAct;
                ga.offset_q = off_q;
                ga.offset_k = off_k;
                ga.offset_v = off_v;
                ga.offset_out = off_aout;
                const uint64_t lbase = static_cast<uint64_t>(attn_idx) * sh.kv_layer_stride;
                ga.tag_kv_k_read = kTagKvRead;
                ga.tag_kv_v_read = kTagKvRead;
                ga.offset_kv_k_read = lbase;
                ga.offset_kv_v_read = lbase + sh.kv_half_bytes;
                ga.tag_kv_k_write = kTagKvWrite;
                ga.tag_kv_v_write = kTagKvWrite;
                ga.offset_kv_k_write = lbase;
                ga.offset_kv_v_write = lbase + sh.kv_half_bytes;
                ga.kv_write_sub256_offs[0] = sub256;
                ga.tag_rope_mask = kTagDyn;
                ga.offset_rope_cos = prog.off_rope_cos;
                ga.offset_rope_sin = prog.off_rope_sin;
                ga.offset_attn_mask = prog.off_attn_mask;
                ga.emit_end_barrier = true;
                ga.barrier_msg_id = take_msg();
                emit_gqa_attention_4core(cmd, ga);
                emit_hyb_lin(off_aout, mix_dst_off, ly.wo_w);
                attn_idx++;
            }

            // --- FFN ---
            const uint32_t q_ffn = static_cast<uint32_t>(2u * il + 1u);
            emit_attnres_route(q_ffn);
            emit_hyb_rmsnorm(1u, H, off_mixed, off_norm, lo.ffn_nw, true, ly.ffn_norm_eps);

            const uint64_t ffn_dst_off = off_sources + static_cast<uint64_t>(2u * il + 2u) * src_stride;
            if (!ly.is_moe) {
                emit_hyb_lin(off_norm, off_dense_gate, ly.ffn_gate_w);
                emit_hyb_lin(off_norm, off_dense_up, ly.ffn_up_w);
                SwiGluConfig sg;
                sg.M = 1u;
                sg.ffn_size = ly.dense_ffn_size;
                sg.act = GluAct::Silu;
                sg.tag_gate = kTagAct;
                sg.offset_gate = off_dense_gate;
                sg.tag_up = kTagAct;
                sg.offset_up = off_dense_up;
                sg.tag_output = kTagAct;
                sg.offset_output = off_dense_gate;
                sg.emit_end_barrier = true;
                sg.barrier_msg_id = take_msg();
                emit_swiglu_4core(cmd, sg);
                emit_hyb_lin(off_dense_gate, ffn_dst_off, ly.ffn_down_w);
            } else {
                // 1. Router norm + on-chip Top-K (SelectedSoftmax = SoftmaxWeight!)
                emit_hyb_rmsnorm(1u, H, off_norm, off_router_norm, lo.router_nw, true, ly.router_norm_eps);
                const auto& rmat = find_whisper_mat(slab.wslab, wbuf, ly.router_w, 0u);
                MoeRouterTopKConfig rcfg;
                rcfg.hidden_size = H;
                rcfg.n_experts = ly.n_experts;
                rcfg.top_k = ly.top_k;
                rcfg.weight_is_quantized = rmat.is_dq2;
                rcfg.weight_bits = rmat.weight_bits;
                rcfg.group_size = rmat.group_size;
                rcfg.sym_zp_bf16 = rmat.sym_zp_bf16;
                rcfg.gating_func = MoeGatingFunc::SoftmaxWeight;
                rcfg.normalize_weights = false;
                rcfg.has_exp_probs_bias = (ly.router_bias != nullptr);
                rcfg.tag_input = kTagAct;
                rcfg.offset_input = off_router_norm;
                rcfg.tag_weight = rmat.weight_tag;
                rcfg.offset_weight = rmat.w_offset;
                rcfg.tag_scale_zp = rmat.weight_tag;
                rcfg.offset_scale_zp = rmat.q_offset;
                rcfg.tag_aux = kTagParams;
                rcfg.offset_iota_u32 = slab.off_iota_u32;
                rcfg.offset_exp_probs_bias = lo.router_bias;
                rcfg.tag_scratch = kTagAct;
                rcfg.offset_router_scores = off_router_scores;
                rcfg.offset_top_idx_eu = off_top_idx_eu;
                rcfg.offset_top_w_eu = off_top_w_eu;
                rcfg.emit_end_barrier = true;
                uint16_t rmsg = take_msg();
                emit_moe_router_topk_4core(cmd, rcfg, rmsg);
                next_msg = (rmsg >= 0x26u) ? 0x18u : static_cast<uint16_t>(rmsg + 1u);

                // 2. Latent down projection: [1, H] -> [1, latent_dim]
                emit_hyb_lin(off_norm, off_latent, ly.latent_down_w);

                // 3. On-chip sparse MoE FFN (DMA_gather on moe_sliced experts!)
                RepackedTensorInfo mg, mu, md;
                {
                    std::lock_guard<std::mutex> lk(moe_wbuf->mu);
                    mg = moe_wbuf->repacked_map.at(moe_wbuf->offset_of(ly.gate_exps_w));
                    mu = moe_wbuf->repacked_map.at(moe_wbuf->offset_of(ly.up_exps_w));
                    md = moe_wbuf->repacked_map.at(moe_wbuf->offset_of(ly.down_exps_w));
                }
                MoeFfnOnChipDecodeConfig mcfg;
                mcfg.hidden_size = ly.latent_dim;
                mcfg.ffn_exp_size = ly.exp_ffn_size;
                mcfg.n_experts = ly.n_experts;
                mcfg.top_k = ly.top_k;
                mcfg.group_size = mg.group_size;
                mcfg.gate_bits = mg.weight_bits;
                mcfg.up_bits = mu.weight_bits;
                mcfg.down_bits = md.weight_bits;
                mcfg.gate_sym_zp = mg.sym_zp_bf16;
                mcfg.up_sym_zp = mu.sym_zp_bf16;
                mcfg.down_sym_zp = md.sym_zp_bf16;
                mcfg.tag_weights = moe_tag;
                mcfg.gate_sliced = mg.moe_sliced;
                mcfg.up_sliced = mu.moe_sliced;
                mcfg.down_sliced = md.moe_sliced;
                mcfg.tag_routing = kTagAct;
                mcfg.offset_top_idx_eu = off_top_idx_eu;
                mcfg.offset_top_w_eu = off_top_w_eu;
                mcfg.tag_act = kTagAct;
                mcfg.offset_norm_x = off_latent;
                mcfg.offset_hidden = off_latent;
                mcfg.offset_out = off_moe_out;
                mcfg.offset_moe_swiglu = off_moe_swiglu;
                mcfg.fuse_residual_add = false;
                mcfg.emit_start_barrier = false;
                mcfg.emit_end_barrier = true;
                uint16_t mmsg = take_msg();
                emit_moe_ffn_decode_onchip_4core(cmd, mcfg, mmsg);
                next_msg = (mmsg >= 0x26u) ? 0x18u : static_cast<uint16_t>(mmsg + 1u);

                // 4. Latent up projection: [1, latent_dim] -> [1, H]
                emit_hyb_lin(off_moe_out, ffn_dst_off, ly.latent_up_w);
            }
        }

        // Final AttnRes mix (query_idx = 2*L) + Output RMSNorm + Output LM Head + Logit Softcap
        emit_attnres_route(static_cast<uint32_t>(2u * g.layers.size()));
        emit_hyb_rmsnorm(1u, H, off_mixed, off_norm, slab.off_out_norm_w, true, g.rms_eps);
        emit_hyb_lin(off_norm, off_logits, g.output_w, out_pad);
        if (g.logit_softcap > 0.0f) {
            LogitSoftcapConfig lc;
            lc.M = 1u;
            lc.N = out_pad;
            lc.cap = g.logit_softcap;
            lc.tag_input = kTagAct;
            lc.offset_input = off_logits;
            lc.tag_output = kTagAct;
            lc.offset_output = off_logits;
            lc.emit_end_barrier = true;
            lc.barrier_msg_id = take_msg();
            emit_logit_softcap_4core(cmd, lc);
        }

        cmd.finalize();
        prog.prog = detail::StaticProgram::upload(*rt, cmd, mmap);
        pit = cs.audio_hybrid_progs.emplace(pkey, std::move(prog)).first;
        cs.audio_hybrid_prog_lru.push_back(pkey);
    }
    auto& prog = pit->second;

    // 5. Stage per-step inputs (sum of 11 embedding rows + RoPE cos/sin + attn_mask)
    {
        std::vector<float> emb_sum(H, 0.0f);
        std::vector<float> row_tmp(H, 0.0f);
        auto ids_raw = fetch_tensor_i64_flat(g.ids_tensor);
        for (const auto& [tbl, byte_off] : g.emb_tables) {
            const size_t idx_pos = byte_off / sizeof(int32_t);
            if (idx_pos >= ids_raw.size()) return false;
            const int64_t row = ids_raw[idx_pos];
            const size_t row_bytes = static_cast<size_t>(tbl->nb[1]);
            const size_t off = static_cast<size_t>(row) * row_bytes;
            std::vector<uint8_t> raw(row_bytes);
            if (tbl->buffer && !ggml_backend_buffer_is_host(tbl->buffer)) {
                BufferContext* tb = find_buffer(tbl->buffer);
                if (tb) tb->read_raw(tb->offset_of(tbl) + off, raw.data(), row_bytes);
            } else if (tbl->data) {
                std::memcpy(raw.data(), reinterpret_cast<const uint8_t*>(tbl->data) + off, row_bytes);
            }
            if (tbl->type == GGML_TYPE_F32) {
                std::memcpy(row_tmp.data(), raw.data(), H * sizeof(float));
            } else if (tbl->type == GGML_TYPE_F16) {
                const auto* p16 = reinterpret_cast<const uint16_t*>(raw.data());
                for (uint32_t j = 0; j < H; ++j) row_tmp[j] = f16_to_f32(p16[j]);
            } else if (tbl->type == GGML_TYPE_BF16) {
                bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(raw.data()), row_tmp.data(), H);
            } else {
                const auto* tr = ggml_get_type_traits(tbl->type);
                if (tr && tr->to_float) tr->to_float(raw.data(), row_tmp.data(), static_cast<int64_t>(H));
            }
            for (uint32_t j = 0; j < H; ++j) emb_sum[j] += row_tmp[j];
        }
        upload_f32_as_bf16_slice(prog.act_ion, prog.off_in_raw, emb_sum.data(), H, mmap);

        if (slab.has_rope_table) {
            const size_t cs_elems = attn_head_dim / 2u;
            std::vector<float> cos_b(cs_elems), sin_b(cs_elems);
            compute_ggml_rope_cos_sin_fast(slab.rope_table, &pos, 1u, cos_b.data(), sin_b.data());
            prog.dyn_ion.upload(cos_b.data(), cs_elems * sizeof(float), prog.off_rope_cos);
            prog.dyn_ion.upload(sin_b.data(), cs_elems * sizeof(float), prog.off_rope_sin);
        }

        std::vector<float> mask(kv_bucket, -1e9f);
        if (g.attn_mask_tensor) {
            auto raw_m = fetch_tensor_as_f32_flat(g.attn_mask_tensor);
            const uint32_t lim = std::min<uint32_t>(kv_bucket, static_cast<uint32_t>(raw_m.size()));
            for (uint32_t j = 0; j < lim; ++j) {
                mask[j] = (std::isfinite(raw_m[j]) && raw_m[j] > -1e9f) ? raw_m[j] : -1e9f;
            }
        } else {
            for (int32_t j = 0; j <= kv_slot; ++j) mask[static_cast<size_t>(j)] = 0.0f;
        }
        prog.dyn_ion.upload(mask.data(), mask.size() * sizeof(float), prog.off_attn_mask);
    }

    // 6. Launch single 1-Launch NPU program for the ENTIRE 11L Hybrid GDN+Attn+MoE+AttnRes step!
    {
        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({prog.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
        req.inputs.push_back({sh.kv_ion.device_addr(), make_tagged_addr(5u, 0), 0});
        const uint64_t kv_w_addr = (sh.kv_ion.device_addr() +
                                    static_cast<uint64_t>(kv_slot) * attn_head_dim * 2ULL) & ~255ULL;
        req.inputs.push_back({kv_w_addr, make_tagged_addr(7u, 0), 0});
        req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({prog.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
        req.inputs.push_back({slab.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
        req.inputs.push_back({sh.gdn_conv_ion.device_addr(), make_tagged_addr(14u, 0), 0});
        req.inputs.push_back({sh.gdn_rec_ion.device_addr(), make_tagged_addr(15u, 0), 0});
        if (moe_wbuf && moe_ggml_buf != w_ggml_buf) {
            req.inputs.push_back({moe_wbuf->base_addr, make_tagged_addr(18u, 0), 0});
        }
        req.inputs.push_back({slab.params_ion.device_addr(), make_tagged_addr(19u, 0), 0});
        req.outputs.push_back({prog.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
        req.outputs.push_back({sh.kv_ion.device_addr(), make_tagged_addr(5u, 0), 0});
        req.outputs.push_back({sh.gdn_conv_ion.device_addr(), make_tagged_addr(14u, 0), 0});
        req.outputs.push_back({sh.gdn_rec_ion.device_addr(), make_tagged_addr(15u, 0), 0});
        prog.prog.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }
    sh.last_pos = pos;

    // 7. Read back logits [out_vocab_total]
    std::vector<float> logits(g.out_vocab_total);
    download_bf16_as_f32_slice(prog.act_ion, prog.off_logits_out, logits.data(), g.out_vocab_total, mmap);
    store_f32_to_tensor(g.logits_out, logits);

    if (ctx.debug && ctx.stats.llm_fused_calls < 16) {
        std::fprintf(stderr, "[cv84x6-audio] FUSED AudioHybridGdnMoe: L=%zu (GDN=%u Attn=%u) H=%u pos=%d kv=%u (1 launch)\n",
                     g.layers.size(), n_gdn, n_attn, H, pos, kv_bucket);
    }
    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ============================================================================
// Pure-Topology 1-Launch Audio Unrolled LSTM / BiLSTM + AdaLN Duration Family
//   - Pattern A: Standalone unrolled LSTM (e.g. Kokoro shared_lstm: 192 -> 1 launch)
//   - Pattern B: Stacked BiLSTM + AdaLN + style concat + duration head
//                (e.g. Kokoro predictor_duration: 1,675 -> 1 launch)
// ============================================================================

struct MatchedUnrolledLstm {
    const ggml_tensor* input_tc = nullptr; // [H_in, T]
    const ggml_tensor* w_ih = nullptr;     // [H_in, 4*H]
    const ggml_tensor* b_ih = nullptr;     // [4*H]
    const ggml_tensor* w_hh = nullptr;     // [H, 4*H]
    const ggml_tensor* h0 = nullptr;       // [H, 1]
    const ggml_tensor* c0 = nullptr;       // [H, 1]
    const ggml_tensor* valid_mask = nullptr; // optional [1, T]
    const ggml_tensor* h_last = nullptr;
    const ggml_tensor* c_last = nullptr;
    bool reverse = false;
    bool preserve_inactive = false;
    uint32_t T = 0;
    uint32_t H_in = 0;
    uint32_t H = 0;
};

bool ac_match_unrolled_lstm_seq(const ggml_tensor* seq_node, MatchedUnrolledLstm& out) {
    out = MatchedUnrolledLstm{};
    if (!seq_node) return false;
    // Collect steps[0..T-1] from CONCAT chain along row dim
    std::vector<const ggml_tensor*> rev_steps;
    const ggml_tensor* cur = ac_strip_reshape_cont(seq_node);
    while (cur && cur->op == GGML_OP_CONCAT && cur->src[0] && cur->src[1]) {
        rev_steps.push_back(ac_strip_reshape_cont(cur->src[1]));
        cur = ac_strip_reshape_cont(cur->src[0]);
    }
    if (cur) rev_steps.push_back(cur);
    if (rev_steps.size() < 2u || rev_steps.size() > 4096u) return false;
    std::vector<const ggml_tensor*> steps(rev_steps.rbegin(), rev_steps.rend());
    out.T = static_cast<uint32_t>(steps.size());

    // Helper: parse one step's hidden node -> (o_gate_pre_sig, cell_node, prev_h_if_preserve, mask_slice)
    auto parse_step_h = [&](const ggml_tensor* h_node,
                            const ggml_tensor*& out_gate_add,
                            const ggml_tensor*& out_cell,
                            const ggml_tensor*& out_prev_h_from_mask,
                            const ggml_tensor*& out_mask_base,
                            bool& out_pres) -> bool {
        out_gate_add = out_cell = out_prev_h_from_mask = out_mask_base = nullptr;
        out_pres = false;
        const ggml_tensor* hn = ac_strip_reshape_cont(h_node);
        if (!hn) return false;
        // Case 1: preserve_inactive_state: ADD(MUL(h_core, REPEAT(slice(mask))), MUL(prev_h, SCALE_BIAS(REPEAT(slice(mask)), -1, 1)))
        if (hn->op == GGML_OP_ADD && hn->src[0] && hn->src[1]) {
            const ggml_tensor* m0 = ac_strip_reshape_cont(hn->src[0]);
            const ggml_tensor* m1 = ac_strip_reshape_cont(hn->src[1]);
            if (m0 && m0->op == GGML_OP_MUL && m1 && m1->op == GGML_OP_MUL &&
                m0->src[0] && m0->src[1] && m1->src[0] && m1->src[1]) {
                auto find_rep_mask = [](const ggml_tensor* t) -> const ggml_tensor* {
                    t = ac_strip_reshape_cont(t);
                    if (t && t->op == GGML_OP_REPEAT && t->src[0]) {
                        return ac_strip_views(t->src[0], true);
                    }
                    return nullptr;
                };
                if (const ggml_tensor* mb = find_rep_mask(m0->src[1])) {
                    out_mask_base = mb;
                    hn = ac_strip_reshape_cont(m0->src[0]);
                    out_prev_h_from_mask = ac_strip_reshape_cont(m1->src[0]);
                    out_pres = true;
                } else if (const ggml_tensor* mb = find_rep_mask(m1->src[1])) {
                    out_mask_base = mb;
                    hn = ac_strip_reshape_cont(m1->src[0]);
                    out_prev_h_from_mask = ac_strip_reshape_cont(m0->src[0]);
                    out_pres = true;
                }
            }
        }
        // Case 2: zero-out inactive: MUL(h_core, REPEAT(slice(mask)))
        if (!out_pres && hn && hn->op == GGML_OP_MUL && hn->src[0] && hn->src[1]) {
            const ggml_tensor* s1 = ac_strip_reshape_cont(hn->src[1]);
            const ggml_tensor* s0 = ac_strip_reshape_cont(hn->src[0]);
            if (s1 && s1->op == GGML_OP_REPEAT && s1->src[0]) {
                out_mask_base = ac_strip_views(s1->src[0], true);
                hn = s0;
            } else if (s0 && s0->op == GGML_OP_REPEAT && s0->src[0]) {
                out_mask_base = ac_strip_views(s0->src[0], true);
                hn = s1;
            }
        }
        // Core: MUL(SIGMOID(slice(gate_add, 3H..4H)), TANH(cell))
        if (!hn || hn->op != GGML_OP_MUL || !hn->src[0] || !hn->src[1]) return false;
        const ggml_tensor* sig_in = nullptr;
        const ggml_tensor* tanh_in = nullptr;
        if (ac_match_unary(hn->src[0], GGML_UNARY_OP_SIGMOID, sig_in) &&
            ac_match_unary(hn->src[1], GGML_UNARY_OP_TANH, tanh_in)) {
            out_gate_add = ac_strip_views(sig_in, true);
            out_cell = ac_strip_reshape_cont(tanh_in);
            return out_gate_add && out_gate_add->op == GGML_OP_ADD && out_gate_add->src[0] && out_gate_add->src[1];
        }
        if (ac_match_unary(hn->src[1], GGML_UNARY_OP_SIGMOID, sig_in) &&
            ac_match_unary(hn->src[0], GGML_UNARY_OP_TANH, tanh_in)) {
            out_gate_add = ac_strip_views(sig_in, true);
            out_cell = ac_strip_reshape_cont(tanh_in);
            return out_gate_add && out_gate_add->op == GGML_OP_ADD && out_gate_add->src[0] && out_gate_add->src[1];
        }
        return false;
    };

    // Helper: extract (proj_x_base, prev_h, w_hh) from gate_add = ADD(slice(proj_x), MUL_MAT(w_hh, prev_h))
    auto parse_gate_add = [&](const ggml_tensor* ga,
                              const ggml_tensor*& proj_x_base,
                              const ggml_tensor*& prev_h,
                              const ggml_tensor*& w_hh) -> bool {
        const ggml_tensor* b_u = nullptr;
        if (ac_match_linear(ga->src[1], prev_h, w_hh, b_u) && !b_u) {
            proj_x_base = ac_strip_views(ga->src[0], true);
            return true;
        }
        if (ac_match_linear(ga->src[0], prev_h, w_hh, b_u) && !b_u) {
            proj_x_base = ac_strip_views(ga->src[1], true);
            return true;
        }
        return false;
    };

    // Helper: extract prev_c from cell_core = ADD(MUL(SIGMOID(f), prev_c), MUL(SIGMOID(i), TANH(cand)))
    auto extract_prev_c = [&](const ggml_tensor* cell_n) -> const ggml_tensor* {
        const ggml_tensor* c = ac_strip_reshape_cont(cell_n);
        if (!c || c->op != GGML_OP_ADD || !c->src[0] || !c->src[1]) return nullptr;
        const ggml_tensor* m0 = ac_strip_reshape_cont(c->src[0]);
        if (m0 && m0->op == GGML_OP_MUL && m0->src[0] && m0->src[1]) {
            const ggml_tensor* s_in = nullptr;
            if (ac_match_unary(m0->src[0], GGML_UNARY_OP_SIGMOID, s_in)) return ac_strip_reshape_cont(m0->src[1]);
            if (ac_match_unary(m0->src[1], GGML_UNARY_OP_SIGMOID, s_in)) return ac_strip_reshape_cont(m0->src[0]);
        }
        return nullptr;
    };

    // Inspect step 0 and step T-1 to determine direction (forward vs reverse)
    const ggml_tensor* ga0 = nullptr; const ggml_tensor* c_s0 = nullptr;
    const ggml_tensor* phm0 = nullptr; const ggml_tensor* mb0 = nullptr; bool pres0 = false;
    if (!parse_step_h(steps[0], ga0, c_s0, phm0, mb0, pres0)) return false;

    const ggml_tensor* px0 = nullptr; const ggml_tensor* ph0 = nullptr; const ggml_tensor* whh0 = nullptr;
    if (!parse_gate_add(ga0, px0, ph0, whh0)) return false;

    const ggml_tensor* gaL = nullptr; const ggml_tensor* c_sL = nullptr;
    const ggml_tensor* phmL = nullptr; const ggml_tensor* mbL = nullptr; bool presL = false;
    if (!parse_step_h(steps[out.T - 1u], gaL, c_sL, phmL, mbL, presL)) return false;
    const ggml_tensor* pxL = nullptr; const ggml_tensor* phL = nullptr; const ggml_tensor* whhL = nullptr;
    if (!parse_gate_add(gaL, pxL, phL, whhL)) return false;
    if (px0 != pxL || whh0 != whhL) return false;

    const ggml_tensor* ph0_u = ac_strip_reshape_cont(ph0);
    const ggml_tensor* phL_u = ac_strip_reshape_cont(phL);
    if (ac_is_leaf(ph0_u)) {
        out.reverse = false;
        out.h0 = ph0_u;
        out.c0 = ac_strip_reshape_cont(extract_prev_c(c_s0));
        out.h_last = steps[out.T - 1u];
        out.c_last = c_sL;
    } else if (ac_is_leaf(phL_u)) {
        out.reverse = true;
        out.h0 = phL_u;
        out.c0 = ac_strip_reshape_cont(extract_prev_c(c_sL));
        out.h_last = steps[0];
        out.c_last = c_s0;
    } else {
        return false;
    }
    if (!ac_is_leaf(out.h0) || !ac_is_leaf(out.c0)) return false;
    out.w_hh = whh0;
    out.valid_mask = mb0;
    out.preserve_inactive = pres0;

    if (!ac_match_linear(px0, out.input_tc, out.w_ih, out.b_ih)) return false;
    out.input_tc = ac_strip_reshape_cont(out.input_tc);
    out.H = static_cast<uint32_t>(out.w_hh->ne[0]);
    out.H_in = static_cast<uint32_t>(out.w_ih->ne[0]);
    if (out.H == 0 || (out.H % 16u) != 0 || out.w_hh->ne[1] != static_cast<int64_t>(4u * out.H)) return false;
    if (out.w_ih->ne[1] != static_cast<int64_t>(4u * out.H)) return false;

    // Spot-check middle step to confirm uniform recurrence chain
    if (out.T >= 3u) {
        const ggml_tensor* gam = nullptr; const ggml_tensor* cm = nullptr;
        const ggml_tensor* phmm = nullptr; const ggml_tensor* mbm = nullptr; bool presm = false;
        if (!parse_step_h(steps[out.T / 2u], gam, cm, phmm, mbm, presm)) return false;
        const ggml_tensor* pxm = nullptr; const ggml_tensor* phm = nullptr; const ggml_tensor* whhm = nullptr;
        if (!parse_gate_add(gam, pxm, phm, whhm) || pxm != px0 || whhm != whh0) return false;
    }
    return true;
}

bool ac_match_unrolled_bilstm(const ggml_tensor* node,
                              MatchedUnrolledLstm& out_fwd,
                              MatchedUnrolledLstm& out_rev) {
    const ggml_tensor* cat = ac_strip_reshape_cont(node);
    if (!cat || cat->op != GGML_OP_CONCAT || !cat->src[0] || !cat->src[1]) return false;
    if (!ac_match_unrolled_lstm_seq(cat->src[0], out_fwd)) return false;
    if (!ac_match_unrolled_lstm_seq(cat->src[1], out_rev)) return false;
    if (out_fwd.reverse || !out_rev.reverse) return false;
    if (out_fwd.input_tc != out_rev.input_tc || out_fwd.T != out_rev.T || out_fwd.H != out_rev.H) return false;
    return true;
}

// Helper: pack any GGML 2D weight [K, N] -> [N_pad, K] BF16 bytes
std::vector<uint16_t> pack_2d_weight_to_bf16(const ggml_tensor* w, uint32_t N_pad = 0u) {
    const uint32_t K = static_cast<uint32_t>(w->ne[0]);
    const uint32_t N = static_cast<uint32_t>(w->ne[1]);
    const uint32_t Np = (N_pad >= N && N_pad > 0) ? N_pad : align_up_u32(N, 16u);
    auto wf = fetch_tensor_as_f32_flat(w);
    std::vector<uint16_t> out(static_cast<size_t>(Np) * K, 0u);
    f32_to_bf16_vec(wf.data(), out.data(), static_cast<size_t>(N) * K);
    return out;
}

// Hardware budget guardrails for unrolled LSTM/BiLSTM fusion:
// - 20-bit hardware cmd_id_dep counter limit is 1,048,575; keep a safe 900,000-cmd ceiling per chunk.
// - Bound total plan ION working set (weights + activations + dynamic buffers) to 256 MiB.
constexpr uint64_t kAudioLstmCmdBudgetLimit = 900000ULL;
constexpr uint64_t kAudioLstmMaxIonBytes = 256ULL << 20;

uint64_t estimate_audio_lstm_dir_cmds(uint32_t T, uint32_t H, uint32_t num_cores) {
    const uint32_t nc = std::max<uint32_t>(1u, num_cores);
    const uint32_t h_per_core = (H + nc - 1u) / nc;
    const uint32_t n_tiles = std::max<uint32_t>(1u, (h_per_core + 15u) / 16u);
    return static_cast<uint64_t>(T) * (140ULL * static_cast<uint64_t>(n_tiles) + 64ULL) + 4096ULL;
}

bool audio_lstm_within_ion_budget(uint64_t act_bytes, uint64_t dyn_bytes, uint64_t w_bytes) {
    if (act_bytes > kAudioLstmMaxIonBytes || dyn_bytes > kAudioLstmMaxIonBytes || w_bytes > kAudioLstmMaxIonBytes) {
        return false;
    }
    const uint64_t sum1 = act_bytes + dyn_bytes;
    if (sum1 < act_bytes || sum1 > kAudioLstmMaxIonBytes) return false;
    const uint64_t sum2 = sum1 + w_bytes;
    return sum2 >= sum1 && sum2 <= kAudioLstmMaxIonBytes;
}

bool try_execute_audio_unrolled_lstm_family(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    if (!cgraph) return false;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes < 100) return false;

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;
    const bool mmap = ctx.opt_mmap_ion;

    // ------------------------------------------------------------------------
    // Pattern A: Standalone Unrolled Single-Direction LSTM
    //   Outputs in graph: sequence_out (CONCAT chain), optional hidden_out, cell_out
    //   (e.g. Kokoro shared_lstm_forward / shared_lstm_reverse: 192 segs -> 1 launch)
    // ------------------------------------------------------------------------
    {
        const ggml_tensor* seq_out = nullptr;
        const ggml_tensor* h_out = nullptr;
        const ggml_tensor* c_out = nullptr;
        for (int i = n_nodes - 1; i >= std::max(0, n_nodes - 32); --i) {
            const ggml_tensor* n = ggml_graph_node(cgraph, i);
            if (!n) continue;
            if (!seq_out && n->op == GGML_OP_CONCAT && n->ne[1] >= 4) {
                seq_out = n;
                break;
            }
        }
        MatchedUnrolledLstm lm;
        if (seq_out && ac_match_unrolled_lstm_seq(seq_out, lm) && ac_is_leaf(lm.input_tc)) {
            // Confirm no post-sequence ops exist beyond h_last / c_last / final cell mask / seq_out
            h_out = lm.h_last;
            c_out = lm.c_last;
            bool only_lstm = true;
            for (int i = n_nodes - 1; i >= 0; --i) {
                const ggml_tensor* n = ggml_graph_node(cgraph, i);
                if (!n) continue;
                if (n == seq_out) break;
                if (n == lm.h_last) { h_out = n; continue; }
                if (n == lm.c_last) { c_out = n; continue; }
                const ggml_tensor* nu = ac_strip_reshape_cont(n);
                if (nu == lm.h_last) { h_out = n; continue; }
                if (nu == lm.c_last) { c_out = n; continue; }
                if (nu == seq_out) { seq_out = n; continue; }
                // Allow trailing final-step cell preserve_inactive mask chain (VIEW/REPEAT/SCALE/MUL/ADD)
                const bool is_cell_mask_op =
                    (n->op == GGML_OP_ADD || n->op == GGML_OP_MUL || n->op == GGML_OP_SCALE ||
                     n->op == GGML_OP_REPEAT || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
                     n->op == GGML_OP_CONT) &&
                    ((n->ne[0] == static_cast<int64_t>(lm.H) && n->ne[1] == 1) ||
                     (n->ne[0] == 1 && n->ne[1] == 1));
                if (is_cell_mask_op) {
                    if (i == n_nodes - 1 && n->ne[0] == static_cast<int64_t>(lm.H) && n->ne[1] == 1) {
                        c_out = n;
                    }
                    continue;
                }
                only_lstm = false;
                break;
            }
            if (only_lstm) {
                const uint64_t est_dir_cmds = estimate_audio_lstm_dir_cmds(lm.T, lm.H, rt->num_cores());
                const uint64_t est_w_bytes =
                    (static_cast<uint64_t>(lm.H_in) + static_cast<uint64_t>(lm.H)) * (4ULL * lm.H) * 2ULL;
                const uint64_t est_act_bytes =
                    static_cast<uint64_t>(lm.T) * (static_cast<uint64_t>(lm.H_in) + 5ULL * lm.H) * 2ULL + 65536ULL;
                const uint64_t est_dyn_bytes = static_cast<uint64_t>(lm.T) * 4ULL + 4096ULL;
                if (est_dir_cmds > kAudioLstmCmdBudgetLimit ||
                    !audio_lstm_within_ion_budget(est_act_bytes, est_dyn_bytes, est_w_bytes)) {
                    return false;
                }
                auto& cs = get_conformer_state(ctx);
                uint64_t pkey = 0x4C53544D30303031ULL;
                pkey = mix_hash(pkey, (static_cast<uint64_t>(lm.T) << 32) | (static_cast<uint64_t>(lm.H_in) << 16) | lm.H);
                pkey = mix_hash(pkey, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());
                pkey = mix_hash(pkey, (lm.reverse ? 1ULL : 0ULL) | (lm.valid_mask ? 2ULL : 0ULL) |
                                      (lm.preserve_inactive ? 4ULL : 0ULL));
                pkey = mix_hash(pkey, reinterpret_cast<uintptr_t>(lm.w_ih->data));
                pkey = mix_hash(pkey, reinterpret_cast<uintptr_t>(lm.w_hh->data));

                auto pit = cs.audio_lstm_plans.find(pkey);
                if (pit == cs.audio_lstm_plans.end()) {
                    if (cs.audio_lstm_plans.size() >= 32u && !cs.audio_lstm_lru.empty()) {
                        rt->sync_if_inflight();
                        cs.audio_lstm_plans.erase(cs.audio_lstm_lru.front());
                        cs.audio_lstm_lru.pop_front();
                    }
                    AudioUnrolledLstmPlan pl;
                    pl.T = lm.T;
                    pl.H_in = lm.H_in;
                    pl.H = lm.H;

                    auto w_ih_bf = pack_2d_weight_to_bf16(lm.w_ih, 4u * lm.H);
                    auto w_hh_bf = pack_2d_weight_to_bf16(lm.w_hh, 4u * lm.H);
                    const uint64_t off_w_ih = 0ULL;
                    const uint64_t off_w_hh = align_up_sz(w_ih_bf.size() * 2u, 4096u);
                    const size_t w_tot = align_up_sz(static_cast<size_t>(off_w_hh) + w_hh_bf.size() * 2u, 4096u);
                    pl.w_ion = rt->alloc_ion(w_tot);
                    pl.w_ion.upload(w_ih_bf.data(), w_ih_bf.size() * 2u, off_w_ih);
                    pl.w_ion.upload(w_hh_bf.data(), w_hh_bf.size() * 2u, off_w_hh);

                    if (lm.b_ih) {
                        auto b_f = fetch_tensor_as_f32_flat(lm.b_ih);
                        b_f.resize(4u * lm.H, 0.0f);
                        pl.params_ion = rt->alloc_ion(align_up_sz(b_f.size() * 4u, 4096u));
                        pl.params_ion.upload(b_f.data(), b_f.size() * 4u, 0u);
                    } else {
                        pl.params_ion = rt->alloc_ion(4096u);
                    }

                    uint64_t ac = 0;
                    auto ab = [&](size_t bytes) {
                        uint64_t o = ac;
                        ac += align_up_sz(std::max<size_t>(bytes, 4096u), 4096u);
                        return o;
                    };
                    pl.off_in = ab(static_cast<size_t>(lm.T) * lm.H_in * 2u);
                    const uint64_t off_px = ab(static_cast<size_t>(lm.T) * 4u * lm.H * 2u);
                    pl.off_h0 = ab(static_cast<size_t>(lm.H) * 2u);
                    pl.off_c0 = ab(static_cast<size_t>(lm.H) * 2u);
                    pl.off_seq_out = ab(static_cast<size_t>(lm.T) * lm.H * 2u);
                    pl.off_h_out = pl.off_h0;
                    pl.off_c_out = pl.off_c0;
                    pl.act_ion = rt->alloc_ion(static_cast<size_t>(ac));
                    if (mmap) pl.act_ion.map();

                    pl.off_mask = 0ULL;
                    pl.dyn_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(lm.T) * 4u, 4096u));
                    if (mmap) pl.dyn_ion.map();

                    MultiCoreCmdBuffer cmd(rt->topology());
                    cmd.emit_all_cores_barrier(0x18u);
                    {
                        Bf16MatMulConfig mm;
                        mm.M = lm.T;
                        mm.K = lm.H_in;
                        mm.N = 4u * lm.H;
                        mm.tag_input = 4u;
                        mm.offset_input = pl.off_in;
                        mm.tag_output = 4u;
                        mm.offset_output = off_px;
                        mm.tag_weight = 11u;
                        mm.offset_weight = off_w_ih;
                        mm.has_bias = (lm.b_ih != nullptr);
                        mm.tag_bias = 19u;
                        mm.offset_bias = 0ULL;
                        mm.emit_barriers = false;
                        emit_bf16_matmul_4core(cmd, mm);
                        cmd.emit_all_cores_barrier(0x19u);
                    }
                    {
                        LstmSeqBf16Config lc;
                        lc.T = lm.T;
                        lc.H = lm.H;
                        lc.reverse = lm.reverse;
                        lc.has_valid_mask = (lm.valid_mask != nullptr);
                        lc.preserve_inactive_state = lm.preserve_inactive;
                        lc.tag_act = 4u;
                        lc.tag_weight = 11u;
                        lc.tag_mask = 10u;
                        lc.offset_proj_x = off_px;
                        lc.offset_w_hh = off_w_hh;
                        lc.offset_h_state = pl.off_h0;
                        lc.offset_c_state = pl.off_c0;
                        lc.offset_out_seq = pl.off_seq_out;
                        lc.offset_valid_mask = pl.off_mask;
                        lc.emit_end_barrier = true;
                        lc.barrier_msg_id = 0x1Au;
                        emit_lstm_seq_bf16_4core(cmd, lc);
                    }
                    cmd.finalize();
                    pl.progs.push_back(detail::StaticProgram::upload(*rt, cmd, mmap));
                    pit = cs.audio_lstm_plans.emplace(pkey, std::move(pl)).first;
                    cs.audio_lstm_lru.push_back(pkey);
                }
                auto& pl = pit->second;

                auto in_f = fetch_tensor_as_f32_flat(lm.input_tc);
                auto h0_f = fetch_tensor_as_f32_flat(lm.h0);
                auto c0_f = fetch_tensor_as_f32_flat(lm.c0);
                upload_f32_as_bf16_slice(pl.act_ion, pl.off_in, in_f.data(), in_f.size(), mmap);
                upload_f32_as_bf16_slice(pl.act_ion, pl.off_h0, h0_f.data(), h0_f.size(), mmap);
                upload_f32_as_bf16_slice(pl.act_ion, pl.off_c0, c0_f.data(), c0_f.size(), mmap);
                if (lm.valid_mask) {
                    auto mf = fetch_tensor_as_f32_flat(lm.valid_mask);
                    pl.dyn_ion.upload(mf.data(), mf.size() * sizeof(float), pl.off_mask);
                }

                for (const auto& pr : pl.progs) {
                    MultiFullnetRequest& req = ctx.launch_req;
                    req.reset_keep_capacity();
                    req.inputs.push_back({pl.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
                    req.inputs.push_back({pl.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
                    req.inputs.push_back({pl.w_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                    req.inputs.push_back({pl.params_ion.device_addr(), make_tagged_addr(19u, 0), 0});
                    req.outputs.push_back({pl.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
                    pr.fill_request(req);
                    rt->launch_sync(req);
                    ctx.stats.multi_fullnet_launches++;
                }

                std::vector<float> seq_f(static_cast<size_t>(lm.T) * lm.H);
                download_bf16_as_f32_slice(pl.act_ion, pl.off_seq_out, seq_f.data(), seq_f.size(), mmap);
                store_f32_to_tensor(seq_out, seq_f);
                if (h_out) {
                    std::vector<float> hf(lm.H);
                    download_bf16_as_f32_slice(pl.act_ion, pl.off_h_out, hf.data(), hf.size(), mmap);
                    store_f32_to_tensor(h_out, hf);
                }
                if (c_out) {
                    std::vector<float> cf(lm.H);
                    download_bf16_as_f32_slice(pl.act_ion, pl.off_c_out, cf.data(), cf.size(), mmap);
                    store_f32_to_tensor(c_out, cf);
                }
                if (ctx.debug) {
                    std::fprintf(stderr, "[cv84x6-audio] FUSED AudioUnrolledLstm: T=%u H_in=%u H=%u rev=%d (1 launch)\n",
                                 lm.T, lm.H_in, lm.H, lm.reverse ? 1 : 0);
                }
                ctx.stats.llm_fused_calls++;
                out_status = GGML_STATUS_SUCCESS;
                return true;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pattern B: Stacked BiLSTM + AdaLayerNorm + Style Concat + Duration Head
    //   (e.g. Kokoro predictor_duration: 12,232 nodes / 1,675 segs -> 1 launch!)
    // ------------------------------------------------------------------------
    {
        const ggml_tensor* dur_clamped = nullptr;
        for (int i = n_nodes - 1; i >= std::max(0, n_nodes - 16); --i) {
            const ggml_tensor* n = ggml_graph_node(cgraph, i);
            if (!n) continue;
            if (!dur_clamped && n->op == GGML_OP_CLAMP) { dur_clamped = n; break; }
        }
        if (dur_clamped && dur_clamped->src[0]) {
            // Trace CLAMP <- ROUND <- DIV(SUM_ROWS(SIGMOID(Linear(dur_proj, BiLSTM_final))), speed)
            const ggml_tensor* rnd = ac_strip_reshape_cont(dur_clamped->src[0]);
            const ggml_tensor* div_n = (rnd && rnd->op == GGML_OP_UNARY && rnd->src[0])
                                           ? ac_strip_reshape_cont(rnd->src[0])
                                           : nullptr;
            if (div_n && div_n->op == GGML_OP_DIV && div_n->src[0] && div_n->src[1]) {
                const ggml_tensor* sum_n = ac_strip_reshape_cont(div_n->src[0]);
                const ggml_tensor* speed_t = ac_strip_views(div_n->src[1], true);
                const ggml_tensor* sig_in = nullptr;
                const ggml_tensor* pred_h = nullptr;
                const ggml_tensor* dur_w = nullptr;
                const ggml_tensor* dur_b = nullptr;
                MatchedUnrolledLstm fin_fwd, fin_rev;
                if (sum_n && sum_n->op == GGML_OP_SUM_ROWS && sum_n->src[0] &&
                    ac_is_leaf(speed_t) &&
                    ac_match_unary(ac_strip_reshape_cont(sum_n->src[0]), GGML_UNARY_OP_SIGMOID, sig_in) &&
                    ac_match_linear(sig_in, pred_h, dur_w, dur_b) &&
                    ac_match_unrolled_bilstm(pred_h, fin_fwd, fin_rev)) {

                    // Now walk backward through stacked (concat_with_style -> AdaLN -> BiLSTM) blocks!
                    struct DurBlock {
                        MatchedUnrolledLstm fwd, rev;
                        const ggml_tensor* ada_w = nullptr;
                        const ggml_tensor* ada_b = nullptr;
                        float ada_eps = 1e-5f;
                    };
                    std::vector<DurBlock> rev_blocks;
                    const ggml_tensor* cur_feat = ac_strip_reshape_cont(fin_fwd.input_tc);
                    const ggml_tensor* dur_feat_out = cur_feat;
                    const ggml_tensor* style_t = nullptr;
                    const ggml_tensor* plbert_in = nullptr;

                    while (cur_feat && cur_feat->op == GGML_OP_CONCAT && cur_feat->src[0] && cur_feat->src[1]) {
                        const ggml_tensor* sty_rep = ac_strip_reshape_cont(cur_feat->src[1]);
                        if (sty_rep && sty_rep->op == GGML_OP_REPEAT && sty_rep->src[0]) {
                            const ggml_tensor* st = ac_strip_views(sty_rep->src[0], true);
                            if (ac_is_leaf(st)) {
                                if (!style_t) style_t = st;
                                else if (style_t != st) break;
                            }
                        }
                        const ggml_tensor* left = ac_strip_reshape_cont(cur_feat->src[0]);
                        if (ac_is_leaf(left)) {
                            plbert_in = left;
                            break;
                        }
                        // Match AdaLayerNorm: ADD(MUL(NORM(bilstm_out), REPEAT(SCALE_BIAS(slice0(lin)))), REPEAT(slice1(lin)))
                        if (!left || left->op != GGML_OP_ADD || !left->src[0] || !left->src[1]) break;
                        const ggml_tensor* amul = ac_strip_reshape_cont(left->src[0]);
                        const ggml_tensor* sh_rep = ac_strip_reshape_cont(left->src[1]);
                        if (!amul || amul->op != GGML_OP_MUL || !amul->src[0] || !amul->src[1]) break;
                        const ggml_tensor* anorm = ac_strip_reshape_cont(amul->src[0]);
                        if (!anorm || anorm->op != GGML_OP_NORM || !anorm->src[0]) break;
                        const ggml_tensor* sh_in = (sh_rep && sh_rep->op == GGML_OP_REPEAT && sh_rep->src[0])
                                                       ? ac_strip_views(sh_rep->src[0], true)
                                                       : nullptr;
                        const ggml_tensor* ada_sty = nullptr;
                        DurBlock blk;
                        blk.ada_eps = ac_op_f32(anorm, 0);
                        if (!sh_in || !ac_match_linear(sh_in, ada_sty, blk.ada_w, blk.ada_b)) break;
                        if (!ac_match_unrolled_bilstm(anorm->src[0], blk.fwd, blk.rev)) break;
                        cur_feat = ac_strip_reshape_cont(blk.fwd.input_tc);
                        rev_blocks.push_back(blk);
                    }

                    if (plbert_in && style_t && !rev_blocks.empty()) {
                        std::vector<DurBlock> blocks(rev_blocks.rbegin(), rev_blocks.rend());
                        const uint32_t T = fin_fwd.T;
                        const uint32_t H = fin_fwd.H; // 256 (BiLSTM out = 2*H = 512)
                        const uint32_t H_bi = 2u * H;
                        const uint32_t style_dim = static_cast<uint32_t>(style_t->ne[0]);
                        const uint32_t H_cat = H_bi + style_dim;
                        const uint32_t dur_out = static_cast<uint32_t>(dur_w->ne[1]);
                        const uint32_t dur_pad = align_up_u32(dur_out, 16u);
                        const float clamp_min = ac_op_f32(dur_clamped, 0);
                        const float clamp_max = ac_op_f32(dur_clamped, 1);

                        const uint64_t est_dir_cmds = estimate_audio_lstm_dir_cmds(T, H, rt->num_cores());
                        const uint64_t est_n_bilstm = static_cast<uint64_t>(blocks.size()) + 1ULL;
                        const uint64_t est_w_bytes =
                            est_n_bilstm * 2ULL * (static_cast<uint64_t>(H_cat) + static_cast<uint64_t>(H)) *
                                (4ULL * H) * 2ULL +
                            static_cast<uint64_t>(H_bi) * static_cast<uint64_t>(dur_pad) * 2ULL;
                        const uint64_t est_act_bytes =
                            static_cast<uint64_t>(T) *
                                (2ULL * H_cat + static_cast<uint64_t>(H_bi) + 4ULL * H + dur_pad) * 2ULL +
                            65536ULL;
                        const uint64_t est_dyn_bytes =
                            static_cast<uint64_t>(T) * 4ULL +
                            static_cast<uint64_t>(blocks.size()) * (2ULL * H_bi * 4ULL + 512ULL) + 8192ULL;
                        if (est_dir_cmds > kAudioLstmCmdBudgetLimit ||
                            !audio_lstm_within_ion_budget(est_act_bytes, est_dyn_bytes, est_w_bytes)) {
                            return false;
                        }
                        const uint32_t dir_flush_watermark = static_cast<uint32_t>(
                            std::min<uint64_t>(500000ULL, kAudioLstmCmdBudgetLimit - est_dir_cmds));

                        auto& cs = get_conformer_state(ctx);
                        uint64_t pkey = 0x4455524C53544D31ULL;
                        pkey = mix_hash(pkey, (static_cast<uint64_t>(T) << 32) | (static_cast<uint64_t>(H) << 16) | style_dim);
                        pkey = mix_hash(pkey, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());
                        pkey = mix_hash(pkey, (static_cast<uint64_t>(blocks.size()) << 8) | (fin_fwd.valid_mask ? 1ULL : 0ULL));
                        pkey = mix_hash(pkey, reinterpret_cast<uintptr_t>(dur_w->data));
                        pkey = mix_hash(pkey, reinterpret_cast<uintptr_t>(blocks[0].fwd.w_ih->data));

                        auto pit = cs.audio_lstm_plans.find(pkey);
                        if (pit == cs.audio_lstm_plans.end()) {
                            if (cs.audio_lstm_plans.size() >= 32u && !cs.audio_lstm_lru.empty()) {
                                rt->sync_if_inflight();
                                cs.audio_lstm_plans.erase(cs.audio_lstm_lru.front());
                                cs.audio_lstm_lru.pop_front();
                            }
                            AudioUnrolledLstmPlan pl;
                            pl.T = T;
                            pl.H_in = static_cast<uint32_t>(plbert_in->ne[0]);
                            pl.H = H;
                            pl.style_dim = style_dim;
                            pl.dur_out_dim = dur_out;
                            pl.dur_out_pad = dur_pad;

                            struct WBlob { uint64_t off; std::vector<uint16_t> data; };
                            std::vector<WBlob> wblobs;
                            uint64_t wc = 0;
                            auto stage_w = [&](const ggml_tensor* t, uint32_t np = 0u) -> uint64_t {
                                wc = align_up_sz(static_cast<size_t>(wc), 256u);
                                const uint64_t o = wc;
                                auto bf = pack_2d_weight_to_bf16(t, np);
                                wc += bf.size() * 2ULL;
                                wblobs.push_back({o, std::move(bf)});
                                return o;
                            };
                            struct PBlob { uint64_t off; std::vector<float> data; };
                            std::vector<PBlob> pblobs;
                            uint64_t pc = 0;
                            auto stage_b = [&](const ggml_tensor* t, uint32_t pad = 0u) -> uint64_t {
                                if (!t) return 0ULL;
                                pc = align_up_sz(static_cast<size_t>(pc), 256u);
                                const uint64_t o = pc;
                                auto vf = fetch_tensor_as_f32_flat(t);
                                if (pad > vf.size()) vf.resize(pad, 0.0f);
                                pc += vf.size() * 4ULL;
                                pblobs.push_back({o, std::move(vf)});
                                return o;
                            };

                            struct BiOffs { uint64_t f_ih, f_hh, f_b, r_ih, r_hh, r_b; };
                            std::vector<BiOffs> blk_offs(blocks.size());
                            for (size_t i = 0; i < blocks.size(); ++i) {
                                blk_offs[i].f_ih = stage_w(blocks[i].fwd.w_ih, 4u * H);
                                blk_offs[i].f_hh = stage_w(blocks[i].fwd.w_hh, 4u * H);
                                blk_offs[i].f_b = stage_b(blocks[i].fwd.b_ih, 4u * H);
                                blk_offs[i].r_ih = stage_w(blocks[i].rev.w_ih, 4u * H);
                                blk_offs[i].r_hh = stage_w(blocks[i].rev.w_hh, 4u * H);
                                blk_offs[i].r_b = stage_b(blocks[i].rev.b_ih, 4u * H);
                            }
                            BiOffs fin_offs;
                            fin_offs.f_ih = stage_w(fin_fwd.w_ih, 4u * H);
                            fin_offs.f_hh = stage_w(fin_fwd.w_hh, 4u * H);
                            fin_offs.f_b = stage_b(fin_fwd.b_ih, 4u * H);
                            fin_offs.r_ih = stage_w(fin_rev.w_ih, 4u * H);
                            fin_offs.r_hh = stage_w(fin_rev.w_hh, 4u * H);
                            fin_offs.r_b = stage_b(fin_rev.b_ih, 4u * H);
                            const uint64_t off_dur_w = stage_w(dur_w, dur_pad);
                            (void)dur_b;

                            pl.w_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(std::max<uint64_t>(wc, 4096ULL)), 4096u));
                            for (const auto& b : wblobs) pl.w_ion.upload(b.data.data(), b.data.size() * 2u, b.off);

                            // Stage unit gamma [H_bi] F32 for unweighted LayerNorm
                            pc = align_up_sz(static_cast<size_t>(pc), 256u);
                            const uint64_t off_ones = pc;
                            std::vector<float> ones_v(H_bi, 1.0f);
                            pc += ones_v.size() * 4ULL;
                            pblobs.push_back({off_ones, std::move(ones_v)});

                            pl.params_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(std::max<uint64_t>(pc, 4096ULL)), 4096u));
                            for (const auto& b : pblobs) pl.params_ion.upload(b.data.data(), b.data.size() * 4u, b.off);

                            // Dyn ION: valid_mask[T] + per-block AdaLN gamma/beta + zero_hc[H]
                            uint64_t dc = 0;
                            pl.off_mask = dc;
                            dc += align_up_sz(static_cast<size_t>(T) * 4u, 256u);
                            pl.ada_mods.resize(blocks.size());
                            for (size_t i = 0; i < blocks.size(); ++i) {
                                auto& am = pl.ada_mods[i];
                                am.in_d = style_dim;
                                am.out_d = 2u * H_bi;
                                am.w = fetch_tensor_as_f32_flat(blocks[i].ada_w);
                                if (blocks[i].ada_b) am.b = fetch_tensor_as_f32_flat(blocks[i].ada_b);
                                am.off_g = dc; dc += align_up_sz(static_cast<size_t>(H_bi) * 4u, 256u);
                                am.off_b = dc; dc += align_up_sz(static_cast<size_t>(H_bi) * 4u, 256u);
                            }
                            const uint64_t off_zero_hc = dc;
                            dc += align_up_sz(static_cast<size_t>(H) * 2u, 256u);
                            pl.dyn_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(std::max<uint64_t>(dc, 4096ULL)), 4096u));
                            {
                                std::vector<uint16_t> z(H, 0u);
                                pl.dyn_ion.upload(z.data(), z.size() * 2u, off_zero_hc);
                            }
                            if (mmap) pl.dyn_ion.map();

                            uint64_t ac = 0;
                            auto ab = [&](size_t bytes) {
                                uint64_t o = ac;
                                ac += align_up_sz(std::max<size_t>(bytes, 4096u), 4096u);
                                return o;
                            };
                            pl.off_in = ab(static_cast<size_t>(T) * H_cat * 2u); // host uploads [plbert | style]
                            const uint64_t off_bi = ab(static_cast<size_t>(T) * H_bi * 2u);
                            const uint64_t off_px = ab(static_cast<size_t>(T) * 4u * H * 2u);
                            const uint64_t off_h_st = ab(static_cast<size_t>(H) * 2u);
                            const uint64_t off_c_st = ab(static_cast<size_t>(H) * 2u);
                            const uint64_t off_feat = ab(static_cast<size_t>(T) * H_cat * 2u);
                            const uint64_t off_logits = ab(static_cast<size_t>(T) * dur_pad * 2u);
                            pl.off_dur_feat_out = off_feat;
                            pl.off_dur_logits_out = off_logits;
                            pl.act_ion = rt->alloc_ion(static_cast<size_t>(ac));
                            if (mmap) pl.act_ion.map();

                            uint16_t next_msg = 0x18u;
                            auto take_msg = [&]() -> uint16_t {
                                uint16_t m = next_msg;
                                next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
                                return m;
                            };

                            auto cmd_ptr = std::make_unique<MultiCoreCmdBuffer>(rt->topology());
                            cmd_ptr->emit_all_cores_barrier(take_msg());
                            auto maybe_flush_cmd = [&](uint32_t watermark) {
                                uint32_t max_id = 0;
                                for (uint32_t c = 0; c < rt->num_cores(); ++c) {
                                    max_id = std::max(max_id, std::max(cmd_ptr->core(c).bdc_cmd_count(),
                                                                       cmd_ptr->core(c).gdma_cmd_count()));
                                }
                                if (max_id > 0u && max_id >= watermark) {
                                    cmd_ptr->finalize();
                                    pl.progs.push_back(detail::StaticProgram::upload(*rt, *cmd_ptr, mmap));
                                    cmd_ptr = std::make_unique<MultiCoreCmdBuffer>(rt->topology());
                                    cmd_ptr->emit_all_cores_barrier(take_msg());
                                }
                            };

                            auto emit_bilstm = [&](uint64_t in_off, uint32_t in_dim, uint64_t out_off,
                                                   const BiOffs& bo, bool has_mask, bool has_fb, bool has_rb) {
                                for (int dir = 0; dir < 2; ++dir) {
                                    // Keep per-chunk cmd_id_dep strictly below 20-bit HW limit (1,048,575)
                                    maybe_flush_cmd(dir_flush_watermark);
                                    auto& cmd = *cmd_ptr;
                                    // Reset h_state, c_state to zero
                                    emit_copy_2d_bf16_4core(cmd, 1u, H, 10u, off_zero_hc, H, 0u, 4u, off_h_st, H, 0u, take_msg());
                                    emit_copy_2d_bf16_4core(cmd, 1u, H, 10u, off_zero_hc, H, 0u, 4u, off_c_st, H, 0u, take_msg());
                                    Bf16MatMulConfig mm;
                                    mm.M = T;
                                    mm.K = in_dim;
                                    mm.N = 4u * H;
                                    mm.tag_input = 4u;
                                    mm.offset_input = in_off;
                                    mm.tag_output = 4u;
                                    mm.offset_output = off_px;
                                    mm.tag_weight = 11u;
                                    mm.offset_weight = (dir == 0) ? bo.f_ih : bo.r_ih;
                                    mm.has_bias = (dir == 0) ? has_fb : has_rb;
                                    mm.tag_bias = 19u;
                                    mm.offset_bias = (dir == 0) ? bo.f_b : bo.r_b;
                                    mm.emit_barriers = false;
                                    emit_bf16_matmul_4core(cmd, mm);
                                    cmd.emit_all_cores_barrier(take_msg());

                                    LstmSeqBf16Config lc;
                                    lc.T = T;
                                    lc.H = H;
                                    lc.reverse = (dir == 1);
                                    lc.has_valid_mask = has_mask;
                                    lc.preserve_inactive_state = false;
                                    lc.tag_act = 4u;
                                    lc.tag_weight = 11u;
                                    lc.tag_mask = 10u;
                                    lc.offset_proj_x = off_px;
                                    lc.offset_w_hh = (dir == 0) ? bo.f_hh : bo.r_hh;
                                    lc.offset_h_state = off_h_st;
                                    lc.offset_c_state = off_c_st;
                                    lc.offset_out_seq = out_off;
                                    lc.out_row_stride = H_bi;
                                    lc.out_col_offset = (dir == 0) ? 0u : H;
                                    lc.offset_valid_mask = pl.off_mask;
                                    lc.emit_end_barrier = true;
                                    lc.barrier_msg_id = take_msg();
                                    emit_lstm_seq_bf16_4core(cmd, lc);
                                }
                            };

                            // Copy initial [plbert | style] into off_feat (so style tail [H_bi..H_cat) is already populated!)
                            emit_copy_2d_bf16_4core(*cmd_ptr, T, H_cat, 4u, pl.off_in, H_cat, 0u, 4u, off_feat, H_cat, 0u, take_msg());

                            for (size_t i = 0; i < blocks.size(); ++i) {
                                emit_bilstm(off_feat, H_cat, off_bi, blk_offs[i],
                                            blocks[i].fwd.valid_mask != nullptr,
                                            blocks[i].fwd.b_ih != nullptr,
                                            blocks[i].rev.b_ih != nullptr);
                                // LayerNorm (unweighted) + AdaLN affine (gamma, beta from dyn_ion)
                                {
                                    LayerNormConfig ln;
                                    ln.M = T;
                                    ln.hidden = H_bi;
                                    ln.eps = blocks[i].ada_eps;
                                    ln.has_bias = false;
                                    ln.tag_input = 4u;
                                    ln.offset_input = off_bi;
                                    ln.tag_weight = 19u;
                                    ln.offset_weight = off_ones;
                                    ln.tag_output = 4u;
                                    ln.offset_output = off_bi;
                                    ln.emit_end_barrier = true;
                                    ln.barrier_msg_id = take_msg();
                                    emit_layernorm_4core(*cmd_ptr, ln);
                                }
                                {
                                    ChannelAffineConfig ca;
                                    ca.M = T;
                                    ca.N = H_bi;
                                    ca.has_scale = true;
                                    ca.has_bias = true;
                                    ca.tag_in = 4u;
                                    ca.tag_out = 4u;
                                    ca.tag_params = 10u;
                                    ca.offset_in = off_bi;
                                    ca.offset_out = off_bi;
                                    ca.offset_scale = pl.ada_mods[i].off_g;
                                    ca.offset_bias = pl.ada_mods[i].off_b;
                                    ca.emit_end_barrier = true;
                                    ca.barrier_msg_id = take_msg();
                                    emit_channel_affine_4core(*cmd_ptr, ca);
                                }
                                // Copy updated [T, H_bi] into left cols [0..H_bi) of off_feat (preserving style cols [H_bi..H_cat)!)
                                emit_copy_2d_bf16_4core(*cmd_ptr, T, H_bi, 4u, off_bi, H_bi, 0u, 4u, off_feat, H_cat, 0u, take_msg());
                            }

                            // Final predictor BiLSTM + duration_proj Linear
                            emit_bilstm(off_feat, H_cat, off_bi, fin_offs,
                                        fin_fwd.valid_mask != nullptr,
                                        fin_fwd.b_ih != nullptr,
                                        fin_rev.b_ih != nullptr);
                            {
                                Bf16MatMulConfig mm;
                                mm.M = T;
                                mm.K = H_bi;
                                mm.N = dur_pad;
                                mm.tag_input = 4u;
                                mm.offset_input = off_bi;
                                mm.tag_output = 4u;
                                mm.offset_output = off_logits;
                                mm.tag_weight = 11u;
                                mm.offset_weight = off_dur_w;
                                mm.has_bias = false;
                                mm.emit_barriers = false;
                                emit_bf16_matmul_4core(*cmd_ptr, mm);
                                cmd_ptr->emit_all_cores_barrier(take_msg());
                            }

                            cmd_ptr->finalize();
                            pl.progs.push_back(detail::StaticProgram::upload(*rt, *cmd_ptr, mmap));
                            pit = cs.audio_lstm_plans.emplace(pkey, std::move(pl)).first;
                            cs.audio_lstm_lru.push_back(pkey);
                        }
                        auto& pl = pit->second;

                        // Stage inputs: [plbert | repeated style] + valid_mask + AdaLN (1+scale, shift)
                        auto pb_f = fetch_tensor_as_f32_flat(plbert_in);
                        auto sty_f = fetch_tensor_as_f32_flat(style_t);
                        std::vector<float> in_cat(static_cast<size_t>(T) * H_cat);
                        for (uint32_t t = 0; t < T; ++t) {
                            std::memcpy(in_cat.data() + static_cast<size_t>(t) * H_cat,
                                        pb_f.data() + static_cast<size_t>(t) * H_bi,
                                        static_cast<size_t>(H_bi) * sizeof(float));
                            std::memcpy(in_cat.data() + static_cast<size_t>(t) * H_cat + H_bi,
                                        sty_f.data(),
                                        static_cast<size_t>(style_dim) * sizeof(float));
                        }
                        upload_f32_as_bf16_slice(pl.act_ion, pl.off_in, in_cat.data(), in_cat.size(), mmap);
                        if (fin_fwd.valid_mask) {
                            auto mf = fetch_tensor_as_f32_flat(fin_fwd.valid_mask);
                            pl.dyn_ion.upload(mf.data(), mf.size() * sizeof(float), pl.off_mask);
                        }
                        for (const auto& am : pl.ada_mods) {
                            std::vector<float> gamma(H_bi, 1.0f), beta(H_bi, 0.0f);
                            for (uint32_t o = 0; o < H_bi; ++o) {
                                float g = am.b.empty() ? 0.0f : am.b[o];
                                float b = am.b.empty() ? 0.0f : am.b[H_bi + o];
                                const float* wg = am.w.data() + static_cast<size_t>(o) * style_dim;
                                const float* wb = am.w.data() + static_cast<size_t>(H_bi + o) * style_dim;
                                for (uint32_t k = 0; k < style_dim; ++k) {
                                    g += sty_f[k] * wg[k];
                                    b += sty_f[k] * wb[k];
                                }
                                gamma[o] = g + 1.0f;
                                beta[o] = b;
                            }
                            pl.dyn_ion.upload(gamma.data(), gamma.size() * sizeof(float), am.off_g);
                            pl.dyn_ion.upload(beta.data(), beta.size() * sizeof(float), am.off_b);
                        }

                        for (const auto& pr : pl.progs) {
                            MultiFullnetRequest& req = ctx.launch_req;
                            req.reset_keep_capacity();
                            req.inputs.push_back({pl.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
                            req.inputs.push_back({pl.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
                            req.inputs.push_back({pl.w_ion.device_addr(), make_tagged_addr(11u, 0), 0});
                            req.inputs.push_back({pl.params_ion.device_addr(), make_tagged_addr(19u, 0), 0});
                            req.outputs.push_back({pl.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
                            pr.fill_request(req);
                            rt->launch_sync(req);
                            ctx.stats.multi_fullnet_launches++;
                        }

                        // Read back duration_features_tc & duration logits -> sigmoid/sum/div/round/clamp
                        std::vector<float> feat_f(static_cast<size_t>(T) * H_cat);
                        download_bf16_as_f32_slice(pl.act_ion, pl.off_dur_feat_out, feat_f.data(), feat_f.size(), mmap);
                        store_f32_to_tensor(dur_feat_out, feat_f);

                        std::vector<float> lo_pad(static_cast<size_t>(T) * dur_pad);
                        download_bf16_as_f32_slice(pl.act_ion, pl.off_dur_logits_out, lo_pad.data(), lo_pad.size(), mmap);
                        std::vector<float> dur_bias_f;
                        if (dur_b) dur_bias_f = fetch_tensor_as_f32_flat(dur_b);
                        const auto sp_v = fetch_tensor_as_f32_flat(speed_t);
                        const float spd = sp_v.empty() ? 1.0f : sp_v[0];
                        std::vector<float> durs(T, 1.0f);
                        for (uint32_t t = 0; t < T; ++t) {
                            double sum = 0.0;
                            const float* row = lo_pad.data() + static_cast<size_t>(t) * dur_pad;
                            for (uint32_t j = 0; j < dur_out; ++j) {
                                const double logit = static_cast<double>(row[j]) +
                                    (j < dur_bias_f.size() ? static_cast<double>(dur_bias_f[j]) : 0.0);
                                sum += 1.0 / (1.0 + std::exp(-logit));
                            }
                            float v = std::round(static_cast<float>(sum) / spd);
                            v = std::max(clamp_min, std::min(clamp_max, v));
                            durs[t] = v;
                        }
                        store_f32_to_tensor(dur_clamped, durs);

                        if (ctx.debug) {
                            std::fprintf(stderr, "[cv84x6-audio] FUSED AudioDurationBiLstm: T=%u blocks=%zu H=%u (%zu launch%s)\n",
                                         T, blocks.size(), H, pl.progs.size(), pl.progs.size() == 1u ? "" : "es");
                        }
                        ctx.stats.llm_fused_calls++;
                        out_status = GGML_STATUS_SUCCESS;
                        return true;
                    }
                }
            }
        }
    }

    return false;
}

// ============================================================================
// Pure-Topology 1-Launch Multi-Stage AdaIN + Snake1D + Conv1D Vocoder Generator
//   (e.g. Kokoro-82M decoder_generator: 89+ Conv1D + 140 MEAN + 57 SIN + 888 REPEAT -> 1 launch!)
// ============================================================================

struct MatchedAudioConv1dSpec {
    const ggml_tensor* w = nullptr;
    const ggml_tensor* b = nullptr;
    uint32_t IC = 0, OC = 0, K = 1, stride = 1, pad = 0, dil = 1;
};

struct MatchedVocoderAdaIn {
    const ggml_tensor* fc_w = nullptr;
    const ggml_tensor* fc_b = nullptr;
    float eps = 1e-5f;
};

struct MatchedVocoderResStep {
    MatchedVocoderAdaIn adain1, adain2;
    const ggml_tensor* alpha1 = nullptr;
    const ggml_tensor* alpha2 = nullptr;
    MatchedAudioConv1dSpec conv1, conv2;
};

struct MatchedVocoderStage {
    MatchedAudioConv1dSpec noise_conv;
    std::vector<MatchedVocoderResStep> noise_res;
    MatchedAudioConv1dSpec up_phase_conv;
    uint32_t up_stride = 1;
    uint32_t up_out_channels = 0;
    bool reflect_pad_left1 = false;
    float pre_up_leaky_slope = 0.1f;
    std::vector<std::vector<MatchedVocoderResStep>> resblocks;
    float stage_avg_scale = 1.0f;
};

struct MatchedAudioVocoderGraph {
    const ggml_tensor* decoder_x_in = nullptr;
    const ggml_tensor* conditioning_in = nullptr;
    const ggml_tensor* style_in = nullptr;
    const ggml_tensor* output_bct = nullptr;
    std::vector<MatchedVocoderStage> stages;
    float post_leaky_slope = 0.01f;
    MatchedAudioConv1dSpec conv_post;
    uint64_t hash = 0;
};

bool ac_match_audio_conv1d_spec(const ggml_tensor* node, const ggml_tensor*& out_x,
                                MatchedAudioConv1dSpec& out) noexcept {
    out = MatchedAudioConv1dSpec{};
    out_x = nullptr;
    if (!node) return false;
    auto unwrap_w = [](const ggml_tensor* t) -> const ggml_tensor* {
        for (int i = 0; i < 8 && t; ++i) {
            if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_CONT ||
                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_DUP ||
                t->op == GGML_OP_CPY) {
                t = t->src[0];
            } else break;
        }
        return t;
    };
    const ggml_tensor* cur = ac_strip_reshape_cont(node);
    if (cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        if (const ggml_tensor* b1 = ac_extract_1d_leaf(cur->src[1])) {
            out.b = b1;
            cur = ac_strip_reshape_cont(cur->src[0]);
        } else if (const ggml_tensor* b0 = ac_extract_1d_leaf(cur->src[0])) {
            out.b = b0;
            cur = ac_strip_reshape_cont(cur->src[1]);
        }
    }
    cur = ac_strip_views(cur, true);
    if (!cur || cur->op != GGML_OP_MUL_MAT || !cur->src[0] || !cur->src[1]) return false;
    const ggml_tensor* s0 = ac_strip_views(cur->src[0], true);
    const ggml_tensor* s1 = ac_strip_views(cur->src[1], true);
    const ggml_tensor* im2 = nullptr;
    const ggml_tensor* wc = nullptr;
    auto is_im2 = [](const ggml_tensor* t) {
        return t && (t->op == GGML_OP_IM2COL
#ifdef CV84X6_GGML_HAS_AUDIO_EXT_OPS
                     || t->op == GGML_OP_IM2COL_FAST_1D
#endif
                    );
    };
    if (is_im2(s0) && s0->src[0] && s0->src[1]) { im2 = s0; wc = unwrap_w(s1); }
    else if (is_im2(s1) && s1->src[0] && s1->src[1]) { im2 = s1; wc = unwrap_w(s0); }
    if (!im2 || !wc) return false;
    const ggml_tensor* w = unwrap_w(im2->src[0]);
    if (!ac_is_leaf(w) || w != wc) return false;
    out.w = w;
    out.K = static_cast<uint32_t>(w->ne[0]);
    out.IC = static_cast<uint32_t>(w->ne[1]);
    out.OC = static_cast<uint32_t>(w->ne[2]);
    out.stride = static_cast<uint32_t>(ac_op_i32(im2, 0));
    out.pad = static_cast<uint32_t>(ac_op_i32(im2, 2));
    out.dil = static_cast<uint32_t>(ac_op_i32(im2, 4));
    out_x = ac_strip_reshape_cont(im2->src[1]);
    return out.K > 0 && out.IC > 0 && out.OC > 0 && out.stride > 0 && out.dil > 0;
}

bool ac_match_snake1d_node(const ggml_tensor* node, const ggml_tensor*& out_x,
                           const ggml_tensor*& out_alpha) noexcept {
    out_x = out_alpha = nullptr;
    const ggml_tensor* add = ac_strip_reshape_cont(node);
    if (!add || add->op != GGML_OP_ADD || !add->src[0] || !add->src[1]) return false;
    for (int side = 0; side < 2; ++side) {
        const ggml_tensor* x_cand = ac_strip_reshape_cont(add->src[side]);
        const ggml_tensor* frac = ac_strip_reshape_cont(add->src[1 - side]);
        if (!frac || (frac->op != GGML_OP_DIV && frac->op != GGML_OP_MUL) || !frac->src[0] || !frac->src[1]) continue;
        const ggml_tensor* sq = ac_strip_reshape_cont(frac->src[0]);
        if (!sq || (sq->op != GGML_OP_SQR && sq->op != GGML_OP_MUL) || !sq->src[0]) continue;
        const ggml_tensor* sn = ac_strip_reshape_cont(sq->src[0]);
        if (!sn || sn->op != GGML_OP_SIN || !sn->src[0]) continue;
        const ggml_tensor* ax = ac_strip_reshape_cont(sn->src[0]);
        if (!ax || ax->op != GGML_OP_MUL || !ax->src[0] || !ax->src[1]) continue;
        const ggml_tensor* a_leaf = ac_extract_1d_leaf(ax->src[1]);
        const ggml_tensor* x_in = ac_strip_reshape_cont(ax->src[0]);
        if (!a_leaf) {
            a_leaf = ac_extract_1d_leaf(ax->src[0]);
            x_in = ac_strip_reshape_cont(ax->src[1]);
        }
        if (a_leaf && x_in == x_cand) {
            out_x = x_in;
            out_alpha = a_leaf;
            return true;
        }
    }
    return false;
}

bool ac_match_adain_1d_node(const ggml_tensor* node, const ggml_tensor*& out_x,
                            const ggml_tensor*& out_style, MatchedVocoderAdaIn& out) noexcept {
    out = MatchedVocoderAdaIn{};
    out_x = out_style = nullptr;
    const ggml_tensor* add = ac_strip_reshape_cont(node);
    if (!add || add->op != GGML_OP_ADD || !add->src[0] || !add->src[1]) return false;
    const ggml_tensor* mul_g = ac_strip_reshape_cont(add->src[0]);
    const ggml_tensor* beta_rep = ac_strip_reshape_cont(add->src[1]);
    if (!mul_g || mul_g->op != GGML_OP_MUL) {
        mul_g = ac_strip_reshape_cont(add->src[1]);
        beta_rep = ac_strip_reshape_cont(add->src[0]);
    }
    if (!mul_g || mul_g->op != GGML_OP_MUL || !mul_g->src[0] || !mul_g->src[1]) return false;
    const ggml_tensor* beta_v = (beta_rep && beta_rep->op == GGML_OP_REPEAT && beta_rep->src[0])
                                    ? ac_strip_views(beta_rep->src[0], true)
                                    : nullptr;
    if (!beta_v || !ac_match_linear(beta_v, out_style, out.fc_w, out.fc_b)) return false;
    out_style = ac_strip_views(out_style, true);

    const ggml_tensor* div_n = ac_strip_reshape_cont(mul_g->src[0]);
    if (!div_n || div_n->op != GGML_OP_DIV) div_n = ac_strip_reshape_cont(mul_g->src[1]);
    if (!div_n || div_n->op != GGML_OP_DIV || !div_n->src[0] || !div_n->src[1]) return false;
    const ggml_tensor* sub_n = ac_strip_reshape_cont(div_n->src[0]);
    if (!sub_n || sub_n->op != GGML_OP_SUB || !sub_n->src[0]) return false;
    out_x = ac_strip_reshape_cont(sub_n->src[0]);

    const ggml_tensor* std_rep = ac_strip_reshape_cont(div_n->src[1]);
    const ggml_tensor* sq_n = (std_rep && std_rep->op == GGML_OP_REPEAT && std_rep->src[0])
                                  ? ac_strip_reshape_cont(std_rep->src[0])
                                  : std_rep;
    if (sq_n && sq_n->op == GGML_OP_SQRT && sq_n->src[0]) {
        const ggml_tensor* sb = ac_strip_reshape_cont(sq_n->src[0]);
        if (sb && sb->op == GGML_OP_SCALE) {
            out.eps = ac_op_f32(sb, 1);
        }
    }
    return out_x != nullptr && ac_is_leaf(out_style);
}

bool ac_match_vocoder_resblock(const ggml_tensor* node, const ggml_tensor*& out_x,
                               const ggml_tensor*& style_ref,
                               std::vector<MatchedVocoderResStep>& out_steps) {
    out_steps.clear();
    std::vector<MatchedVocoderResStep> rev;
    const ggml_tensor* cur = ac_strip_reshape_cont(node);
    while (cur && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1]) {
        MatchedVocoderResStep st;
        const ggml_tensor* br = cur->src[0];
        const ggml_tensor* skip = cur->src[1];
        const ggml_tensor* x1 = nullptr;
        if (!ac_match_audio_conv1d_spec(br, x1, st.conv2)) {
            br = cur->src[1];
            skip = cur->src[0];
            if (!ac_match_audio_conv1d_spec(br, x1, st.conv2)) break;
        }
        const ggml_tensor* x2 = nullptr;
        if (!ac_match_snake1d_node(x1, x2, st.alpha2)) break;
        const ggml_tensor* x3 = nullptr;
        const ggml_tensor* sty2 = nullptr;
        if (!ac_match_adain_1d_node(x2, x3, sty2, st.adain2)) break;
        const ggml_tensor* x4 = nullptr;
        if (!ac_match_audio_conv1d_spec(x3, x4, st.conv1)) break;
        const ggml_tensor* x5 = nullptr;
        if (!ac_match_snake1d_node(x4, x5, st.alpha1)) break;
        const ggml_tensor* x6 = nullptr;
        const ggml_tensor* sty1 = nullptr;
        if (!ac_match_adain_1d_node(x5, x6, sty1, st.adain1)) break;
        if (ac_strip_reshape_cont(x6) != ac_strip_reshape_cont(skip)) break;
        if (!style_ref) style_ref = sty1;
        else if (style_ref != sty1 || style_ref != sty2) break;
        rev.push_back(st);
        cur = ac_strip_reshape_cont(skip);
    }
    if (rev.empty()) return false;
    out_steps.assign(rev.rbegin(), rev.rend());
    out_x = cur;
    return true;
}

bool match_audio_vocoder_generator(const ggml_cgraph* cgraph, MatchedAudioVocoderGraph& out) {
    out = MatchedAudioVocoderGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 500 || n_nodes > 12000) return false;

    auto vdbg = [&](const char*, const ggml_tensor* = nullptr) -> bool { return false; };

    const ggml_tensor* last = ggml_graph_node(cg, n_nodes - 1);
    if (!last || last->type != GGML_TYPE_F32 || last->ne[2] != 1 || last->ne[3] != 1) return vdbg("last", last);
    out.output_bct = last;

    // 1. conv_post <- leaky_relu(current, 0.01)
    const ggml_tensor* post_in = nullptr;
    if (!ac_match_audio_conv1d_spec(last, post_in, out.conv_post)) return vdbg("conv_post", last);
    const ggml_tensor* post_lr = ac_strip_reshape_cont(post_in);
    if (!post_lr || post_lr->op != GGML_OP_LEAKY_RELU || !post_lr->src[0]) return vdbg("post_lr", post_lr);
    out.post_leaky_slope = ac_op_f32(post_lr, 0);

    // 2. Walk stages backward
    std::vector<MatchedVocoderStage> rev_stages;
    const ggml_tensor* cur = ac_strip_reshape_cont(post_lr->src[0]);
    while (cur && cur->op == GGML_OP_SCALE && cur->src[0]) {
        MatchedVocoderStage st;
        st.stage_avg_scale = ac_op_f32(cur, 0);
        // Collect parallel resblocks summed by ADD chain (stop once add_cur itself is a ResBlock)
        std::vector<const ggml_tensor*> rev_rb_nodes;
        const ggml_tensor* add_cur = ac_strip_reshape_cont(cur->src[0]);
        while (add_cur && add_cur->op == GGML_OP_ADD && add_cur->src[0] && add_cur->src[1]) {
            const ggml_tensor* tmp_x = nullptr;
            MatchedAudioConv1dSpec tmp_c;
            if (ac_match_audio_conv1d_spec(add_cur->src[0], tmp_x, tmp_c) ||
                ac_match_audio_conv1d_spec(add_cur->src[1], tmp_x, tmp_c)) {
                break;
            }
            rev_rb_nodes.push_back(add_cur->src[1]);
            add_cur = ac_strip_reshape_cont(add_cur->src[0]);
        }
        if (add_cur) rev_rb_nodes.push_back(add_cur);
        if (rev_rb_nodes.size() < 2u || rev_rb_nodes.size() > 6u) { vdbg("rb_cnt", add_cur); break; }

        const ggml_tensor* stage_x = nullptr;
        bool rb_ok = true;
        st.resblocks.resize(rev_rb_nodes.size());
        for (size_t j = 0; j < rev_rb_nodes.size(); ++j) {
            const ggml_tensor* rbn = rev_rb_nodes[rev_rb_nodes.size() - 1u - j];
            const ggml_tensor* rx = nullptr;
            if (!ac_match_vocoder_resblock(rbn, rx, out.style_in, st.resblocks[j])) {
                vdbg("rb_match", rbn);
                rb_ok = false;
                break;
            }
            if (!stage_x) stage_x = rx;
            else if (stage_x != rx) { vdbg("rb_x_mismatch", rx); rb_ok = false; break; }
        }
        if (!rb_ok || !stage_x || stage_x->op != GGML_OP_ADD || !stage_x->src[0] || !stage_x->src[1]) {
            vdbg("stage_x", stage_x);
            break;
        }

        // stage_x = ADD(up_out, source_out)
        const ggml_tensor* up_side = nullptr;
        const ggml_tensor* src_side = nullptr;
        const ggml_tensor* nconv_out = nullptr;
        if (ac_match_vocoder_resblock(stage_x->src[1], nconv_out, out.style_in, st.noise_res)) {
            src_side = stage_x->src[1];
            up_side = stage_x->src[0];
        } else if (ac_match_vocoder_resblock(stage_x->src[0], nconv_out, out.style_in, st.noise_res)) {
            src_side = stage_x->src[0];
            up_side = stage_x->src[1];
        } else {
            vdbg("noise_res", stage_x);
            break;
        }
        (void)src_side;
        const ggml_tensor* cond_cand = nullptr;
        if (!ac_match_audio_conv1d_spec(nconv_out, cond_cand, st.noise_conv)) { vdbg("noise_conv", nconv_out); break; }
        cond_cand = ac_strip_views(cond_cand, true);
        if (!ac_is_leaf(cond_cand)) { vdbg("cond_leaf", cond_cand); break; }
        if (!out.conditioning_in) out.conditioning_in = cond_cand;
        else if (out.conditioning_in != cond_cand) { vdbg("cond_mismatch", cond_cand); break; }

        // Match optional ReflectPadLeft1 -> PhaseShuffle Conv1d -> LeakyReLU
        const ggml_tensor* up_n = ac_strip_reshape_cont(up_side);
        if (up_n && up_n->op == GGML_OP_PAD_REFLECT_1D && up_n->src[0]) {
            st.reflect_pad_left1 = true;
            up_n = ac_strip_reshape_cont(up_n->src[0]);
        }
        // Phase shuffle: RESHAPE(CONT(PERMUTE(RESHAPE(phases, T, stride, OC, 1), 1, 0, 2, 3)))
        const ggml_tensor* perm = up_n;
        while (perm && (perm->op == GGML_OP_RESHAPE || perm->op == GGML_OP_CONT) && perm->src[0]) {
            perm = perm->src[0];
        }
        if (!perm || perm->op != GGML_OP_PERMUTE || !perm->src[0]) { vdbg("up_perm", perm); break; }
        const ggml_tensor* ph_r = perm->src[0]; // [T, stride, OC, 1]
        st.up_stride = static_cast<uint32_t>(ph_r->ne[1]);
        st.up_out_channels = static_cast<uint32_t>(ph_r->ne[2]);
        const ggml_tensor* pre_up_lr = nullptr;
        if (!ac_match_audio_conv1d_spec(ph_r, pre_up_lr, st.up_phase_conv)) { vdbg("up_phase_conv", ph_r); break; }
        pre_up_lr = ac_strip_reshape_cont(pre_up_lr);
        if (!pre_up_lr || pre_up_lr->op != GGML_OP_LEAKY_RELU || !pre_up_lr->src[0]) { vdbg("pre_up_lr", pre_up_lr); break; }
        st.pre_up_leaky_slope = ac_op_f32(pre_up_lr, 0);

        rev_stages.push_back(std::move(st));
        cur = ac_strip_reshape_cont(pre_up_lr->src[0]);
    }
    if (rev_stages.empty() || !ac_is_leaf(cur) || !out.style_in || !out.conditioning_in) {
        return vdbg("end_stages", cur);
    }
    out.decoder_x_in = cur;
    out.stages.assign(rev_stages.rbegin(), rev_stages.rend());

    uint64_t h = 0x564F4347454E3031ULL;
    h = mix_hash(h, (static_cast<uint64_t>(out.decoder_x_in->ne[0]) << 32) | out.decoder_x_in->ne[1]);
    h = mix_hash(h, (static_cast<uint64_t>(out.conditioning_in->ne[0]) << 32) | out.stages.size());
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.conv_post.w->data));
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.stages[0].up_phase_conv.w->data));
    out.hash = h;
    return true;
}

bool try_execute_audio_vocoder_generator(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    MatchedAudioVocoderGraph g;
    if (!match_audio_vocoder_generator(cgraph, g)) return false;

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;
    const bool mmap = ctx.opt_mmap_ion;

    auto& cs = get_conformer_state(ctx);
    const uint64_t pkey = mix_hash(g.hash, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());
    auto pit = cs.audio_vocoder_plans.find(pkey);
    if (pit == cs.audio_vocoder_plans.end()) {
        if (cs.audio_vocoder_plans.size() >= 8u && !cs.audio_vocoder_lru.empty()) {
            rt->sync_if_inflight();
            cs.audio_vocoder_plans.erase(cs.audio_vocoder_lru.front());
            cs.audio_vocoder_lru.pop_front();
        }

        AudioVocoderGenPlan pl;
        pl.T_dec = static_cast<uint32_t>(g.decoder_x_in->ne[0]);
        pl.C_dec = static_cast<uint32_t>(g.decoder_x_in->ne[1]);
        pl.T_cond = static_cast<uint32_t>(g.conditioning_in->ne[0]);
        pl.C_cond = static_cast<uint32_t>(g.conditioning_in->ne[1]);
        pl.T_out = static_cast<uint32_t>(g.output_bct->ne[0]);
        pl.C_out = static_cast<uint32_t>(g.output_bct->ne[1]);
        pl.style_dim = static_cast<uint32_t>(g.style_in->ne[0]);

        struct WBlob { uint64_t off; std::vector<uint16_t> data; };
        std::vector<WBlob> wblobs;
        uint64_t wc = 0;
        struct PBlob { uint64_t off; std::vector<float> data; };
        std::vector<PBlob> pblobs;
        uint64_t pc = 0;
        uint64_t dc = 0;
        uint64_t max_scratch = 4096ULL;

        auto stage_conv = [&](const MatchedAudioConv1dSpec& cs_spec, uint32_t L_in,
                              AudioConv1dConfig& out_cfg, AudioConv1dScratchPlan& out_sp) {
            out_cfg = AudioConv1dConfig{};
            out_cfg.N = 1u;
            out_cfg.IC = cs_spec.IC;
            out_cfg.L_in = L_in;
            out_cfg.OC = cs_spec.OC;
            out_cfg.K = cs_spec.K;
            out_cfg.stride = cs_spec.stride;
            out_cfg.pad_left = cs_spec.pad;
            out_cfg.pad_right = cs_spec.pad;
            out_cfg.dil = cs_spec.dil;
            out_cfg.has_bias = (cs_spec.b != nullptr);
            out_sp = plan_audio_conv1d_scratch(out_cfg);
            max_scratch = std::max(max_scratch, out_sp.total_scratch_bytes);

            // Pack weight [OC, IC, K] -> [oc_pad, k_pad] BF16 (dst[oc*k_pad + k*IC + ic])
            auto wf = fetch_tensor_as_f32_flat(cs_spec.w);
            std::vector<uint16_t> wb(static_cast<size_t>(out_sp.oc_pad) * out_sp.k_pad, 0u);
            for (uint32_t oc = 0; oc < cs_spec.OC; ++oc) {
                uint16_t* dst = wb.data() + static_cast<size_t>(oc) * out_sp.k_pad;
                for (uint32_t ic = 0; ic < cs_spec.IC; ++ic) {
                    for (uint32_t k = 0; k < cs_spec.K; ++k) {
                        const size_t sidx = (static_cast<size_t>(oc) * cs_spec.IC + ic) * cs_spec.K + k;
                        dst[static_cast<size_t>(k) * cs_spec.IC + ic] = f32_to_bf16(wf[sidx]);
                    }
                }
            }
            wc = align_up_sz(static_cast<size_t>(wc), 256u);
            out_cfg.offset_weight = wc;
            wc += wb.size() * 2ULL;
            wblobs.push_back({out_cfg.offset_weight, std::move(wb)});

            if (cs_spec.b) {
                auto bf = fetch_tensor_as_f32_flat(cs_spec.b);
                bf.resize(out_sp.oc_pad, 0.0f);
                pc = align_up_sz(static_cast<size_t>(pc), 256u);
                out_cfg.offset_bias = pc;
                pc += bf.size() * 4ULL;
                pblobs.push_back({out_cfg.offset_bias, std::move(bf)});
            }
        };

        auto stage_snake = [&](const ggml_tensor* alpha_t, uint32_t C, uint64_t& off_a, uint64_t& off_inv) {
            auto af = fetch_tensor_as_f32_flat(alpha_t);
            af.resize(C, 1.0f);
            std::vector<float> inv(C);
            for (uint32_t c = 0; c < C; ++c) inv[c] = 1.0f / (af[c] + 1e-9f);
            pc = align_up_sz(static_cast<size_t>(pc), 256u);
            off_a = pc; pc += af.size() * 4ULL; pblobs.push_back({off_a, std::move(af)});
            pc = align_up_sz(static_cast<size_t>(pc), 256u);
            off_inv = pc; pc += inv.size() * 4ULL; pblobs.push_back({off_inv, std::move(inv)});
        };

        auto stage_adain = [&](const MatchedVocoderAdaIn& ad, uint32_t C, uint64_t& off_g, uint64_t& off_b) {
            AudioVocoderGenPlan::AdaInHostLin hl;
            hl.in_d = pl.style_dim;
            hl.C = C;
            hl.w = fetch_tensor_as_f32_flat(ad.fc_w);
            if (ad.fc_b) hl.b = fetch_tensor_as_f32_flat(ad.fc_b);
            dc = align_up_sz(static_cast<size_t>(dc), 256u);
            off_g = dc; dc += static_cast<size_t>(C) * 4ULL;
            dc = align_up_sz(static_cast<size_t>(dc), 256u);
            off_b = dc; dc += static_cast<size_t>(C) * 4ULL;
            hl.off_gamma = off_g;
            hl.off_beta = off_b;
            pl.adains.push_back(std::move(hl));
        };

        // Determine max activation buffer sizes across stages
        uint64_t max_buf_elems = static_cast<uint64_t>(pl.C_dec) * pl.T_dec;
        uint64_t max_phase_elems = 0;
        {
            uint32_t cur_T = pl.T_dec;
            for (const auto& st : g.stages) {
                const uint32_t ph_T = (cur_T + 2u * st.up_phase_conv.pad - st.up_phase_conv.dil * (st.up_phase_conv.K - 1u) - 1u) / st.up_phase_conv.stride + 1u;
                max_phase_elems = std::max(max_phase_elems, static_cast<uint64_t>(st.up_phase_conv.OC) * ph_T);
                cur_T = cur_T * st.up_stride + (st.reflect_pad_left1 ? 1u : 0u);
                max_buf_elems = std::max(max_buf_elems, static_cast<uint64_t>(st.up_out_channels) * cur_T);
            }
            max_buf_elems = std::max(max_buf_elems, static_cast<uint64_t>(pl.C_out) * pl.T_out);
        }

        uint64_t ac = 0;
        auto ab = [&](uint64_t elems) {
            uint64_t o = ac;
            ac += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return o;
        };
        pl.off_dec_in = ab(static_cast<uint64_t>(pl.C_dec) * pl.T_dec);
        pl.off_cond_in = ab(static_cast<uint64_t>(pl.C_cond) * pl.T_cond);
        const uint64_t off_cur = ab(max_buf_elems);
        const uint64_t off_up_ph = ab(std::max(max_phase_elems, max_buf_elems));
        const uint64_t off_x = ab(max_buf_elems);
        const uint64_t off_src = ab(max_buf_elems);
        const uint64_t off_rb_cur = ab(max_buf_elems);
        const uint64_t off_rb_tmp = ab(max_buf_elems);
        const uint64_t off_stage_sum = ab(max_buf_elems);
        pl.off_out = ab(static_cast<uint64_t>(pl.C_out) * pl.T_out);

        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        constexpr uint8_t kTagAct = 4u;
        constexpr uint8_t kTagDyn = 10u;
        constexpr uint8_t kTagW = 11u;
        constexpr uint8_t kTagScr = 17u;
        constexpr uint8_t kTagPar = 19u;

        auto cmd_ptr = std::make_unique<MultiCoreCmdBuffer>(rt->topology());
        cmd_ptr->emit_all_cores_barrier(take_msg());
        auto maybe_flush_voc = [&](uint32_t watermark) {
            uint32_t max_id = 0;
            for (uint32_t c = 0; c < rt->num_cores(); ++c) {
                max_id = std::max(max_id, std::max(cmd_ptr->core(c).bdc_cmd_count(),
                                                   cmd_ptr->core(c).gdma_cmd_count()));
            }
            if (max_id >= watermark) {
                cmd_ptr->finalize();
                pl.progs.push_back(detail::StaticProgram::upload(*rt, *cmd_ptr, mmap));
                cmd_ptr = std::make_unique<MultiCoreCmdBuffer>(rt->topology());
                cmd_ptr->emit_all_cores_barrier(take_msg());
            }
        };

        auto emit_conv_op = [&](const MatchedAudioConv1dSpec& sp_spec, uint32_t L_in,
                                uint64_t in_off, uint64_t out_off) -> uint32_t {
            AudioConv1dConfig cc;
            AudioConv1dScratchPlan csp;
            stage_conv(sp_spec, L_in, cc, csp);
            cc.tag_in = kTagAct;
            cc.tag_out = kTagAct;
            cc.tag_scratch = kTagScr;
            cc.tag_weight = kTagW;
            cc.tag_bias = kTagPar;
            cc.offset_in = in_off;
            cc.offset_out = out_off;
            cc.offset_nlc_in = 0ULL;
            cc.offset_im2col = csp.nlc_in_bytes;
            cc.offset_nlc_out = csp.nlc_in_bytes + csp.im2col_bytes;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = take_msg();
            emit_audio_conv1d_4core(*cmd_ptr, cc);
            return csp.L_out;
        };

        auto emit_add_op = [&](uint32_t C, uint32_t L, uint64_t a_off, uint64_t b_off, uint64_t o_off) {
            ElemwiseBin2dConfig ec;
            ec.op = DiffusionBinOp::Add;
            ec.M = C;
            ec.N = L;
            ec.tag_a = kTagAct;
            ec.tag_b = kTagAct;
            ec.tag_out = kTagAct;
            ec.offset_a = a_off;
            ec.offset_b = b_off;
            ec.offset_out = o_off;
            ec.emit_end_barrier = true;
            ec.barrier_msg_id = take_msg();
            emit_elemwise_bin_4core(*cmd_ptr, ec);
        };

        auto emit_resblock_op = [&](const std::vector<MatchedVocoderResStep>& steps,
                                    uint32_t C, uint32_t L, uint64_t in_off, uint64_t out_off) {
            emit_copy_2d_bf16_4core(*cmd_ptr, C, L, kTagAct, in_off, L, 0u, kTagAct, out_off, L, 0u, take_msg());
            for (const auto& step : steps) {
                maybe_flush_voc(600000u);
                uint64_t g1 = 0, b1 = 0, a1 = 0, ia1 = 0;
                stage_adain(step.adain1, C, g1, b1);
                stage_snake(step.alpha1, C, a1, ia1);
                {
                    InstanceNorm1dAffineConfig ic;
                    ic.C = C; ic.T = L; ic.eps = step.adain1.eps; ic.has_mask = false;
                    ic.tag_in = kTagAct; ic.tag_out = kTagAct; ic.tag_params = kTagDyn;
                    ic.offset_in = out_off; ic.offset_out = off_rb_tmp;
                    ic.offset_gamma = g1; ic.offset_beta = b1;
                    ic.emit_end_barrier = true; ic.barrier_msg_id = take_msg();
                    emit_instance_norm_1d_4core(*cmd_ptr, ic);
                }
                {
                    Snake1dConfig sc;
                    sc.N = 1u; sc.C = C; sc.L = L;
                    sc.tag_in = kTagAct; sc.tag_out = kTagAct; sc.tag_aux = kTagPar;
                    sc.offset_in = off_rb_tmp; sc.offset_out = off_rb_tmp;
                    sc.offset_alpha = a1; sc.offset_inv_beta = ia1;
                    sc.emit_end_barrier = true; sc.barrier_msg_id = take_msg();
                    emit_snake_1d_4core(*cmd_ptr, sc);
                }
                emit_conv_op(step.conv1, L, off_rb_tmp, off_up_ph);

                uint64_t g2 = 0, b2 = 0, a2 = 0, ia2 = 0;
                stage_adain(step.adain2, C, g2, b2);
                stage_snake(step.alpha2, C, a2, ia2);
                {
                    InstanceNorm1dAffineConfig ic;
                    ic.C = C; ic.T = L; ic.eps = step.adain2.eps; ic.has_mask = false;
                    ic.tag_in = kTagAct; ic.tag_out = kTagAct; ic.tag_params = kTagDyn;
                    ic.offset_in = off_up_ph; ic.offset_out = off_rb_tmp;
                    ic.offset_gamma = g2; ic.offset_beta = b2;
                    ic.emit_end_barrier = true; ic.barrier_msg_id = take_msg();
                    emit_instance_norm_1d_4core(*cmd_ptr, ic);
                }
                {
                    Snake1dConfig sc;
                    sc.N = 1u; sc.C = C; sc.L = L;
                    sc.tag_in = kTagAct; sc.tag_out = kTagAct; sc.tag_aux = kTagPar;
                    sc.offset_in = off_rb_tmp; sc.offset_out = off_rb_tmp;
                    sc.offset_alpha = a2; sc.offset_inv_beta = ia2;
                    sc.emit_end_barrier = true; sc.barrier_msg_id = take_msg();
                    emit_snake_1d_4core(*cmd_ptr, sc);
                }
                emit_conv_op(step.conv2, L, off_rb_tmp, off_up_ph);
                emit_add_op(C, L, out_off, off_up_ph, out_off);
            }
        };

        // Copy decoder_x_in -> off_cur
        emit_copy_2d_bf16_4core(*cmd_ptr, pl.C_dec, pl.T_dec, kTagAct, pl.off_dec_in, pl.T_dec, 0u,
                                kTagAct, off_cur, pl.T_dec, 0u, take_msg());
        uint32_t cur_C = pl.C_dec;
        uint32_t cur_T = pl.T_dec;

        for (size_t si = 0; si < g.stages.size(); ++si) {
            maybe_flush_voc(600000u);
            const auto& st = g.stages[si];
            // 1. source = noise_res(noise_conv(conditioning_in))
            const uint32_t src_T = emit_conv_op(st.noise_conv, pl.T_cond, pl.off_cond_in, off_rb_cur);
            emit_resblock_op(st.noise_res, st.noise_conv.OC, src_T, off_rb_cur, off_src);

            // 2. x = PhaseShuffle(Conv1d(LeakyReLU(cur, slope))) + optional ReflectPadLeft1 + source
            {
                LeakyReluConfig lrc;
                lrc.M = cur_C; lrc.N = cur_T; lrc.negative_slope = st.pre_up_leaky_slope;
                lrc.tag_in = kTagAct; lrc.tag_out = kTagAct;
                lrc.offset_in = off_cur; lrc.offset_out = off_cur;
                lrc.emit_end_barrier = true; lrc.barrier_msg_id = take_msg();
                emit_leaky_relu_4core(*cmd_ptr, lrc);
            }
            const uint32_t ph_T = emit_conv_op(st.up_phase_conv, cur_T, off_cur, off_up_ph);
            // Phase shuffle [OC, stride, ph_T] -> [OC, ph_T, stride] = [OC, ph_T * stride]
            {
                BatchedTranspose2dBf16Config bt;
                bt.batch = st.up_out_channels;
                bt.rows = st.up_stride;
                bt.cols = ph_T;
                bt.tag_in = kTagAct;
                bt.tag_out = kTagAct;
                bt.offset_in = off_up_ph;
                bt.offset_out = st.reflect_pad_left1 ? off_rb_cur : off_x;
                bt.emit_end_barrier = true;
                bt.barrier_msg_id = take_msg();
                emit_batched_transpose_2d_4core(*cmd_ptr, bt);
            }
            uint32_t next_T = ph_T * st.up_stride;
            if (st.reflect_pad_left1) {
                const uint32_t pad_T = next_T + 1u;
                emit_copy_2d_bf16_4core(*cmd_ptr, st.up_out_channels, 1u, kTagAct, off_rb_cur, next_T, 1u,
                                        kTagAct, off_x, pad_T, 0u, take_msg());
                emit_copy_2d_bf16_4core(*cmd_ptr, st.up_out_channels, next_T, kTagAct, off_rb_cur, next_T, 0u,
                                        kTagAct, off_x, pad_T, 1u, take_msg());
                next_T = pad_T;
            }
            cur_C = st.up_out_channels;
            cur_T = next_T;
            emit_add_op(cur_C, cur_T, off_x, off_src, off_x);

            // 3. Parallel ResBlocks summed & scaled by 1/3
            for (size_t j = 0; j < st.resblocks.size(); ++j) {
                emit_resblock_op(st.resblocks[j], cur_C, cur_T, off_x, off_rb_cur);
                if (j == 0u) {
                    emit_copy_2d_bf16_4core(*cmd_ptr, cur_C, cur_T, kTagAct, off_rb_cur, cur_T, 0u,
                                            kTagAct, off_stage_sum, cur_T, 0u, take_msg());
                } else {
                    emit_add_op(cur_C, cur_T, off_stage_sum, off_rb_cur, off_stage_sum);
                }
            }
            {
                Scale2dConfig sc;
                sc.rows = cur_C; sc.cols = cur_T; sc.scale = st.stage_avg_scale;
                sc.tag_in = kTagAct; sc.tag_out = kTagAct;
                sc.offset_in = off_stage_sum; sc.offset_out = off_cur;
                sc.emit_end_barrier = true; sc.barrier_msg_id = take_msg();
                emit_scale_4core(*cmd_ptr, sc);
            }
        }

        // Final LeakyReLU(0.01) + conv_post
        {
            LeakyReluConfig lrc;
            lrc.M = cur_C; lrc.N = cur_T; lrc.negative_slope = g.post_leaky_slope;
            lrc.tag_in = kTagAct; lrc.tag_out = kTagAct;
            lrc.offset_in = off_cur; lrc.offset_out = off_cur;
            lrc.emit_end_barrier = true; lrc.barrier_msg_id = take_msg();
            emit_leaky_relu_4core(*cmd_ptr, lrc);
        }
        emit_conv_op(g.conv_post, cur_T, off_cur, pl.off_out);

        cmd_ptr->finalize();
        pl.progs.push_back(detail::StaticProgram::upload(*rt, *cmd_ptr, mmap));

        pl.w_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(std::max<uint64_t>(wc, 4096ULL)), 4096u));
        for (const auto& b : wblobs) pl.w_ion.upload(b.data.data(), b.data.size() * 2u, b.off);
        pl.params_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(std::max<uint64_t>(pc, 4096ULL)), 4096u));
        for (const auto& b : pblobs) pl.params_ion.upload(b.data.data(), b.data.size() * 4u, b.off);
        pl.act_ion = rt->alloc_ion(static_cast<size_t>(ac));
        if (mmap) pl.act_ion.map();
        pl.scratch_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(max_scratch), 4096u));
        pl.dyn_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(std::max<uint64_t>(dc, 4096ULL)), 4096u));
        if (mmap) pl.dyn_ion.map();

        pit = cs.audio_vocoder_plans.emplace(pkey, std::move(pl)).first;
        cs.audio_vocoder_lru.push_back(pkey);
    }
    auto& pl = pit->second;

    // Upload decoder_x_in, conditioning_in, and all AdaIN (gamma, beta) computed from style_in
    {
        auto dec_f = fetch_tensor_as_f32_flat(g.decoder_x_in);
        auto cond_f = fetch_tensor_as_f32_flat(g.conditioning_in);
        auto sty_f = fetch_tensor_as_f32_flat(g.style_in);
        upload_f32_as_bf16_slice(pl.act_ion, pl.off_dec_in, dec_f.data(), dec_f.size(), mmap);
        upload_f32_as_bf16_slice(pl.act_ion, pl.off_cond_in, cond_f.data(), cond_f.size(), mmap);
        for (const auto& ad : pl.adains) {
            std::vector<float> gamma(ad.C), beta(ad.C);
            for (uint32_t c = 0; c < ad.C; ++c) {
                float g_v = ad.b.empty() ? 0.0f : ad.b[c];
                float b_v = ad.b.empty() ? 0.0f : ad.b[ad.C + c];
                const float* wg = ad.w.data() + static_cast<size_t>(c) * ad.in_d;
                const float* wb = ad.w.data() + static_cast<size_t>(ad.C + c) * ad.in_d;
                for (uint32_t k = 0; k < ad.in_d; ++k) {
                    g_v += sty_f[k] * wg[k];
                    b_v += sty_f[k] * wb[k];
                }
                gamma[c] = g_v + 1.0f;
                beta[c] = b_v;
            }
            pl.dyn_ion.upload(gamma.data(), gamma.size() * sizeof(float), ad.off_gamma);
            pl.dyn_ion.upload(beta.data(), beta.size() * sizeof(float), ad.off_beta);
        }
    }

    // Launch NPU program chunk(s) for the ENTIRE Vocoder Generator (1 launch normally)!
    for (const auto& pr : pl.progs) {
        MultiFullnetRequest& req = ctx.launch_req;
        req.reset_keep_capacity();
        req.inputs.push_back({pl.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
        req.inputs.push_back({pl.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
        req.inputs.push_back({pl.w_ion.device_addr(), make_tagged_addr(11u, 0), 0});
        req.inputs.push_back({pl.scratch_ion.device_addr(), make_tagged_addr(17u, 0), 0});
        req.inputs.push_back({pl.params_ion.device_addr(), make_tagged_addr(19u, 0), 0});
        req.outputs.push_back({pl.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
        pr.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }

    std::vector<float> out_f(static_cast<size_t>(pl.C_out) * pl.T_out);
    download_bf16_as_f32_slice(pl.act_ion, pl.off_out, out_f.data(), out_f.size(), mmap);
    store_f32_to_tensor(g.output_bct, out_f);

    if (ctx.debug) {
        std::fprintf(stderr, "[cv84x6-audio] FUSED AudioVocoderGenerator: stages=%zu T=%u->%u C=%u->%u adains=%zu (%zu launch%s)\n",
                     g.stages.size(), pl.T_dec, pl.T_out, pl.C_dec, pl.C_out, pl.adains.size(),
                     pl.progs.size(), pl.progs.size() == 1u ? "" : "es");
    }
    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ============================================================================
// Pure-Topology Hybrid ShortConv + Gated-SWA Audio Stack Engine
// Covers:
//   8a. Streaming Conv2D/DW2D Stem + Hybrid ShortConv/SWA Audio Encoder
//   8b. Bidirectional Gated-Attention + 3D-Batched-Head Codebook Depthformer
//       (including the all-known codebook feedback embedding fast graph)
//   8c. Streaming FSQ + Hybrid ShortConv/Gated-SWA Codec Waveform Decoder
// Zero model-name hardcoding: pure GGML DAG topology, shape & op_params match.
// ============================================================================

struct MatchedAudioLfmLayer {
    bool is_shortconv = false;
    const ggml_tensor* ln1_w = nullptr;
    float ln1_eps = 1e-5f;
    const ggml_tensor* attn_post_w = nullptr;
    float attn_post_eps = 1e-5f;

    // ShortConv branch
    const ggml_tensor* conv_pw1_w = nullptr;
    const ggml_tensor* conv_dw_w = nullptr;
    const ggml_tensor* conv_pw2_w = nullptr;
    const ggml_tensor* state_in_conv = nullptr;
    const ggml_tensor* state_out_conv = nullptr;
    uint32_t conv_kernel = 0;

    // GQA Attention branch
    const ggml_tensor* q_w = nullptr;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* q_norm_w = nullptr;
    const ggml_tensor* k_norm_w = nullptr;
    float qk_norm_eps = 1e-5f;
    const ggml_tensor* attn_gate_w = nullptr; // optional per-head sigmoid gate [H, n_heads]
    const ggml_tensor* state_in_k = nullptr;
    const ggml_tensor* state_in_v = nullptr;
    const ggml_tensor* state_out_k = nullptr;
    const ggml_tensor* state_out_v = nullptr;
    const ggml_tensor* positions = nullptr;
    const ggml_tensor* kq_mask = nullptr;
    RopeOpSpec rope;
    float attn_scale = 0.0f;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t kv_prefix = 0;

    // SwiGLU FFN
    const ggml_tensor* ln2_w = nullptr;
    float ln2_eps = 1e-5f;
    const ggml_tensor* ffn_gate_w = nullptr;
    const ggml_tensor* ffn_up_w = nullptr;
    const ggml_tensor* ffn_down_w = nullptr;
    const ggml_tensor* ffn_post_w = nullptr;
    float ffn_post_eps = 1e-5f;
    uint32_t ffn_size = 0;
};

// Prove that `outer` is a zero-offset contiguous RESHAPE alias of `inner`, sharing
// the exact same backing storage, element type, element count, and element order.
// Used because ggml_set_output(outer) propagates GGML_TENSOR_FLAG_OUTPUT down view_src.
bool lfm_is_contiguous_reshape_alias(const ggml_tensor* outer, const ggml_tensor* inner) noexcept {
    if (!outer || !inner || outer == inner) return false;
    if (outer->type != inner->type || !ggml_is_contiguous(outer) || !ggml_is_contiguous(inner)) {
        return false;
    }
    if (ggml_nelements(outer) != ggml_nelements(inner)) return false;
    const ggml_tensor* cur = outer;
    int hops = 0;
    while (cur && cur != inner && hops < 8) {
        if (cur->op != GGML_OP_RESHAPE || !cur->view_src || cur->view_offs != 0) return false;
        if (cur->type != cur->view_src->type || !ggml_is_contiguous(cur) ||
            !ggml_is_contiguous(cur->view_src) ||
            ggml_nelements(cur) != ggml_nelements(cur->view_src)) {
            return false;
        }
        if (cur->data && cur->view_src->data && cur->data != cur->view_src->data) return false;
        if (cur->buffer && cur->view_src->buffer && cur->buffer != cur->view_src->buffer) return false;
        cur = cur->view_src;
        ++hops;
    }
    return cur == inner;
}

// Exact state_out VIEW matcher: verifies shape, strides, exact byte offset into
// `src_cat`, and uniqueness among OUTPUT nodes in `cg` (allowing contiguous 0-offset
// RESHAPE aliases such as reshape(cont(tail)) whose view_src inherited OUTPUT).
const ggml_tensor* lfm_find_exact_state_out_view(
    ggml_cgraph* cg, int n_nodes, const ggml_tensor* src_cat,
    int64_t exp_ne0, int64_t exp_ne1, int64_t exp_ne2, int64_t exp_ne3,
    size_t exp_nb0, size_t exp_nb1, size_t exp_nb2, size_t exp_nb3,
    size_t exp_view_offs) {
    if (!cg || !src_cat) return nullptr;
    const ggml_tensor* found = nullptr;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cg, i);
        if (!n || (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) continue;
        const ggml_tensor* u = n;
        const ggml_tensor* view_node = nullptr;
        int view_count = 0;
        while (u) {
            if (u->op == GGML_OP_RESHAPE || u->op == GGML_OP_CONT) {
                u = u->src[0];
            } else if (u->op == GGML_OP_VIEW) {
                view_node = u;
                ++view_count;
                u = u->src[0] ? u->src[0] : u->view_src;
            } else {
                break;
            }
        }
        if (view_count != 1 || !view_node || u != src_cat) continue;
        if (view_node->type != src_cat->type) return nullptr;
        if (view_node->ne[0] != exp_ne0 || view_node->ne[1] != exp_ne1 ||
            view_node->ne[2] != exp_ne2 || view_node->ne[3] != exp_ne3) {
            return nullptr;
        }
        if (view_node->nb[0] != exp_nb0 ||
            (exp_ne1 > 1 && view_node->nb[1] != exp_nb1) ||
            (exp_ne2 > 1 && view_node->nb[2] != exp_nb2) ||
            (exp_ne3 > 1 && view_node->nb[3] != exp_nb3)) {
            return nullptr;
        }
        if (view_node->view_offs != exp_view_offs) return nullptr;
        if (ggml_nelements(n) != exp_ne0 * exp_ne1 * exp_ne2 * exp_ne3) return nullptr;
        if (found != nullptr) {
            if (lfm_is_contiguous_reshape_alias(n, found)) {
                found = n; // Prefer outermost contiguous reshape alias
                continue;
            }
            if (lfm_is_contiguous_reshape_alias(found, n)) {
                continue; // Inner view_src inherited OUTPUT flag from found
            }
            return nullptr; // Distinct non-alias OUTPUT node on same window
        }
        found = n;
    }
    return found;
}

inline uint32_t lfm_f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline bool lfm_rope_specs_equal(const RopeOpSpec& a, const RopeOpSpec& b) noexcept {
    return a.n_dims == b.n_dims && a.mode == b.mode && a.n_ctx_orig == b.n_ctx_orig &&
           a.freq_factors == b.freq_factors &&
           lfm_f32_bits(a.freq_base) == lfm_f32_bits(b.freq_base) &&
           lfm_f32_bits(a.freq_scale) == lfm_f32_bits(b.freq_scale) &&
           lfm_f32_bits(a.ext_factor) == lfm_f32_bits(b.ext_factor) &&
           lfm_f32_bits(a.attn_factor) == lfm_f32_bits(b.attn_factor) &&
           lfm_f32_bits(a.beta_fast) == lfm_f32_bits(b.beta_fast) &&
           lfm_f32_bits(a.beta_slow) == lfm_f32_bits(b.beta_slow);
}

bool lfm_add_tensor_key(AudioLfmSlabDesc& desc, const ggml_tensor* t, bool optional_null = false) {
    if (!t) {
        if (!optional_null) return false;
        desc.tensors.push_back(AudioLfmTensorKey{});
        return true;
    }
    if (!t->data || !t->buffer) return false;
    BufferContext* bc = find_buffer(t->buffer);
    if (!bc) return false;
    AudioLfmTensorKey tk;
    tk.buffer = t->buffer;
    tk.buffer_id = bc->buffer_id;
    tk.write_epoch = bc->write_epoch.load(std::memory_order_acquire);
    tk.clear_epoch = bc->clear_epoch.load(std::memory_order_acquire);
    tk.data_addr = reinterpret_cast<uintptr_t>(t->data);
    tk.type = static_cast<int32_t>(t->type);
    for (int d = 0; d < 4; ++d) {
        tk.ne[d] = t->ne[d];
        tk.nb[d] = t->nb[d];
    }
    desc.tensors.push_back(tk);
    if (std::find(desc.tracked_buffers.begin(), desc.tracked_buffers.end(), t->buffer) ==
        desc.tracked_buffers.end()) {
        desc.tracked_buffers.push_back(t->buffer);
    }
    return true;
}

void lfm_append_layer_desc(AudioLfmSlabDesc& desc, const MatchedAudioLfmLayer& ly, bool& ok) {
    desc.params.push_back(ly.is_shortconv ? 1ULL : 0ULL);
    desc.params.push_back(lfm_f32_bits(ly.ln1_eps));
    desc.params.push_back(lfm_f32_bits(ly.attn_post_eps));
    desc.params.push_back(lfm_f32_bits(ly.ln2_eps));
    desc.params.push_back(lfm_f32_bits(ly.ffn_post_eps));
    desc.params.push_back(ly.ffn_size);
    ok = ok && lfm_add_tensor_key(desc, ly.ln1_w);
    ok = ok && lfm_add_tensor_key(desc, ly.attn_post_w, true);
    ok = ok && lfm_add_tensor_key(desc, ly.ln2_w);
    ok = ok && lfm_add_tensor_key(desc, ly.ffn_gate_w);
    ok = ok && lfm_add_tensor_key(desc, ly.ffn_up_w);
    ok = ok && lfm_add_tensor_key(desc, ly.ffn_down_w);
    ok = ok && lfm_add_tensor_key(desc, ly.ffn_post_w, true);
    if (ly.is_shortconv) {
        desc.params.push_back(ly.conv_kernel);
        ok = ok && lfm_add_tensor_key(desc, ly.conv_pw1_w);
        ok = ok && lfm_add_tensor_key(desc, ly.conv_dw_w);
        ok = ok && lfm_add_tensor_key(desc, ly.conv_pw2_w);
    } else {
        desc.params.push_back(lfm_f32_bits(ly.qk_norm_eps));
        desc.params.push_back(lfm_f32_bits(ly.attn_scale));
        desc.params.push_back(ly.n_heads);
        desc.params.push_back(ly.n_kv_heads);
        desc.params.push_back(ly.head_dim);
        desc.params.push_back(ly.kv_prefix);
        desc.params.push_back(static_cast<uint64_t>(static_cast<uint32_t>(ly.rope.n_dims)));
        desc.params.push_back(static_cast<uint64_t>(static_cast<uint32_t>(ly.rope.mode)));
        desc.params.push_back(static_cast<uint64_t>(static_cast<uint32_t>(ly.rope.n_ctx_orig)));
        desc.params.push_back(lfm_f32_bits(ly.rope.freq_base));
        desc.params.push_back(lfm_f32_bits(ly.rope.freq_scale));
        desc.params.push_back(lfm_f32_bits(ly.rope.ext_factor));
        desc.params.push_back(lfm_f32_bits(ly.rope.attn_factor));
        desc.params.push_back(lfm_f32_bits(ly.rope.beta_fast));
        desc.params.push_back(lfm_f32_bits(ly.rope.beta_slow));
        ok = ok && lfm_add_tensor_key(desc, ly.q_w);
        ok = ok && lfm_add_tensor_key(desc, ly.k_w);
        ok = ok && lfm_add_tensor_key(desc, ly.v_w);
        ok = ok && lfm_add_tensor_key(desc, ly.o_w);
        ok = ok && lfm_add_tensor_key(desc, ly.q_norm_w);
        ok = ok && lfm_add_tensor_key(desc, ly.k_norm_w);
        ok = ok && lfm_add_tensor_key(desc, ly.attn_gate_w, true);
    }
}

uint64_t lfm_hash_slab_desc(const AudioLfmSlabDesc& desc) noexcept {
    uint64_t h = mix_hash(0xA0D101F3CAFEBABEULL, desc.kind);
    h = mix_hash(h, desc.params.size());
    for (uint64_t p : desc.params) h = mix_hash(h, p);
    h = mix_hash(h, desc.tensors.size());
    for (const auto& tk : desc.tensors) {
        h = mix_hash(h, tk.buffer_id);
        h = mix_hash(h, tk.write_epoch);
        h = mix_hash(h, tk.clear_epoch);
        h = mix_hash(h, tk.data_addr);
        h = mix_hash(h, static_cast<uint64_t>(static_cast<uint32_t>(tk.type)));
        for (int d = 0; d < 4; ++d) {
            h = mix_hash(h, static_cast<uint64_t>(tk.ne[d]));
            h = mix_hash(h, static_cast<uint64_t>(tk.nb[d]));
        }
    }
    return h;
}

// Strict whole-graph equivalence guard: proves that (1) every expected leaf input is a
// true graph leaf not computed by any node in `cg`, (2) every explicit OUTPUT node and
// the final graph node are in `covered_outputs`, and (3) every node in `cg` is reachable
// from `covered_outputs` without crossing `expected_leaves` (so no side branches,
// preceding computations, or uncovered side effects exist).
bool lfm_verify_full_graph_coverage(
    ggml_cgraph* cg,
    const std::vector<const ggml_tensor*>& covered_outputs,
    const std::vector<const ggml_tensor*>& expected_leaves) {
    if (!cg) return false;
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes <= 0 || covered_outputs.empty()) return false;

    std::unordered_set<const ggml_tensor*> graph_nodes;
    graph_nodes.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* nd = ggml_graph_node(cg, i);
        if (!nd) return false;
        graph_nodes.insert(nd);
    }

    std::unordered_set<const ggml_tensor*> leaf_set;
    leaf_set.reserve(expected_leaves.size() * 2u + 8u);
    for (const ggml_tensor* lf : expected_leaves) {
        if (!lf) continue;
        if (!ac_is_leaf(lf) || graph_nodes.count(lf) != 0) return false;
        leaf_set.insert(lf);
    }

    std::unordered_set<const ggml_tensor*> out_set;
    out_set.reserve(covered_outputs.size() * 4u + 8u);
    for (const ggml_tensor* o : covered_outputs) {
        if (!o || graph_nodes.count(o) == 0) return false;
        out_set.insert(o);
        // ggml_set_output(o) propagates GGML_TENSOR_FLAG_OUTPUT down view_src.
        // Mark exact contiguous 0-offset RESHAPE ancestors of `o` as covered aliases
        // since writing `o` writes the identical byte range in identical element order.
        const ggml_tensor* cur = o;
        int hops = 0;
        while (cur && cur->op == GGML_OP_RESHAPE && cur->view_src && hops < 8) {
            if (!lfm_is_contiguous_reshape_alias(cur, cur->view_src)) break;
            if (graph_nodes.count(cur->view_src) != 0) {
                out_set.insert(cur->view_src);
            }
            cur = cur->view_src;
            ++hops;
        }
    }

    if (out_set.count(ggml_graph_node(cg, n_nodes - 1)) == 0) return false;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* nd = ggml_graph_node(cg, i);
        if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 && out_set.count(nd) == 0) {
            return false;
        }
    }

    // Walk backward from covered_outputs stopping at expected_leaves and verify every
    // node in `cg` is reached and no unexpected leaf or uncomputed dependency slips in.
    std::unordered_set<const ggml_tensor*> visited;
    visited.reserve(static_cast<size_t>(n_nodes) * 2u);
    std::vector<const ggml_tensor*> stack(covered_outputs.begin(), covered_outputs.end());
    while (!stack.empty()) {
        const ggml_tensor* cur = stack.back();
        stack.pop_back();
        if (!cur || !visited.insert(cur).second) continue;
        if (leaf_set.count(cur) != 0) continue;
        if (graph_nodes.count(cur) == 0) {
            // Reached a tensor outside `cg` that was not declared in expected_leaves!
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (cur->src[s]) stack.push_back(cur->src[s]);
        }
        if (cur->view_src) stack.push_back(cur->view_src);
    }

    for (int i = 0; i < n_nodes; ++i) {
        if (visited.count(ggml_graph_node(cg, i)) == 0) return false;
    }
    return true;
}

size_t lfm_slab_ion_bytes(const AudioLfmModelSlab& s) noexcept {
    size_t b = 0;
    if (s.wslab.ion.valid()) b += s.wslab.ion.size();
    if (s.aux_ion.valid()) b += s.aux_ion.size();
    if (s.pad_w_ion.valid()) b += s.pad_w_ion.size();
    return b;
}

size_t lfm_prog_ion_bytes(const AudioLfmProg& p) noexcept {
    size_t b = 0;
    if (p.act_ion.valid()) b += p.act_ion.size();
    if (p.state_ion.valid()) b += p.state_ion.size();
    if (p.dyn_ion.valid()) b += p.dyn_ion.size();
    return b;
}

void lfm_evict_slab_locked(ConformerBackendState& cs, uint64_t slab_key) {
    for (auto pit = cs.audio_lfm_progs.begin(); pit != cs.audio_lfm_progs.end();) {
        if (pit->second.owner_slab_key == slab_key) {
            const uint64_t pk = pit->first;
            pit = cs.audio_lfm_progs.erase(pit);
            cs.audio_lfm_prog_lru.erase(
                std::remove(cs.audio_lfm_prog_lru.begin(), cs.audio_lfm_prog_lru.end(), pk),
                cs.audio_lfm_prog_lru.end());
        } else {
            ++pit;
        }
    }
    cs.audio_lfm_slabs.erase(slab_key);
    cs.audio_lfm_slab_lru.erase(
        std::remove(cs.audio_lfm_slab_lru.begin(), cs.audio_lfm_slab_lru.end(), slab_key),
        cs.audio_lfm_slab_lru.end());
}

void lfm_evict_stale_slabs_locked(ConformerBackendState& cs) {
    std::vector<uint64_t> stale_keys;
    for (const auto& kv : cs.audio_lfm_slabs) {
        bool stale = false;
        for (const auto& tk : kv.second.desc.tensors) {
            if (!tk.buffer) continue;
            BufferContext* bc = find_buffer(tk.buffer);
            if (!bc || bc->buffer_id != tk.buffer_id ||
                bc->write_epoch.load(std::memory_order_acquire) != tk.write_epoch ||
                bc->clear_epoch.load(std::memory_order_acquire) != tk.clear_epoch) {
                stale = true;
                break;
            }
        }
        if (stale) stale_keys.push_back(kv.first);
    }
    for (uint64_t k : stale_keys) {
        lfm_evict_slab_locked(cs, k);
    }
}

void lfm_enforce_cache_budget_locked(ConformerBackendState& cs, uint64_t keep_slab_key) {
    lfm_evict_stale_slabs_locked(cs);
    while (cs.audio_lfm_progs.size() > ConformerBackendState::kMaxAudioLfmProgs &&
           !cs.audio_lfm_prog_lru.empty()) {
        const uint64_t ev = cs.audio_lfm_prog_lru.front();
        cs.audio_lfm_prog_lru.pop_front();
        cs.audio_lfm_progs.erase(ev);
    }
    auto total_bytes = [&]() -> size_t {
        size_t tot = 0;
        for (const auto& kv : cs.audio_lfm_slabs) tot += kv.second.ion_bytes;
        for (const auto& kv : cs.audio_lfm_progs) tot += kv.second.ion_bytes;
        return tot;
    };
    while ((cs.audio_lfm_slabs.size() > ConformerBackendState::kMaxAudioLfmSlabs ||
            total_bytes() > ConformerBackendState::kMaxAudioLfmIonBytes) &&
           cs.audio_lfm_slab_lru.size() > 1u) {
        uint64_t victim = 0;
        bool found = false;
        for (uint64_t k : cs.audio_lfm_slab_lru) {
            if (k != keep_slab_key) {
                victim = k;
                found = true;
                break;
            }
        }
        if (!found) break;
        lfm_evict_slab_locked(cs, victim);
    }
}

struct LiveConformerStates {
    std::mutex mu;
    std::unordered_set<ConformerBackendState*> live;
};

LiveConformerStates& live_conformer_states() {
    static LiveConformerStates s;
    return s;
}

// Match an optional RMSNorm(no bias) and return inner tensor + weight + eps.
// Verifies unstripped MUL operands and RMS_NORM dim 0 agree with out_w->ne[0]
// so axis-splitting reshapes around RMS_NORM (e.g. [H/2, 2*C]) are rejected.
bool lfm_match_rmsnorm(const ggml_tensor* node, const ggml_tensor*& out_x,
                       const ggml_tensor*& out_w, float& out_eps) noexcept {
    out_x = out_w = nullptr;
    out_eps = 1e-5f;
    if (!node) return false;
    const ggml_tensor* cur = ac_strip_reshape_cont(node);
    if (!cur || cur->op != GGML_OP_MUL || !cur->src[0] || !cur->src[1]) return false;
    const ggml_tensor* norm_arg = nullptr;
    const ggml_tensor* w_arg = nullptr;
    if (const ggml_tensor* w1 = ac_extract_1d_leaf(cur->src[1])) {
        out_w = w1;
        w_arg = cur->src[1];
        norm_arg = cur->src[0];
    } else if (const ggml_tensor* w0 = ac_extract_1d_leaf(cur->src[0])) {
        out_w = w0;
        w_arg = cur->src[0];
        norm_arg = cur->src[1];
    } else {
        return false;
    }
    const ggml_tensor* norm_n = ac_strip_reshape_cont(norm_arg);
    if (!norm_n || norm_n->op != GGML_OP_RMS_NORM || !norm_n->src[0]) return false;
    const int64_t norm_dim = out_w->ne[0];
    if (norm_dim <= 0 || norm_n->ne[0] != norm_dim || norm_arg->ne[0] != norm_dim ||
        w_arg->ne[0] != norm_dim || cur->ne[0] != norm_dim || norm_n->src[0]->ne[0] != norm_dim) {
        return false;
    }
    if (!ggml_is_contiguous(norm_n) || !ggml_is_contiguous(norm_arg) ||
        !ggml_is_contiguous(w_arg) || !ggml_is_contiguous(norm_n->src[0])) {
        return false;
    }
    for (int d = 1; d < 4; ++d) {
        if (w_arg->ne[d] != 1 && w_arg->ne[d] != norm_arg->ne[d]) return false;
    }
    out_eps = ac_op_f32(norm_n, 0);
    out_x = ac_strip_reshape_cont(norm_n->src[0]);
    return out_x != nullptr && std::isfinite(out_eps) && out_eps >= 0.0f;
}

// Verify that an attention input tensor `t` (expected logical shape [D, seq, n_h, 1],
// or [seq, D, n_h, 1] when `v_transposed` is true) maps every logical coordinate
// (d, s, h) through an arbitrary chain of {PERMUTE, TRANSPOSE, RESHAPE, CONT, CPY}
// strictly to linear element index `d + h * D + s * (D * n_h)` in the contiguous
// source tensor `out_src`.
bool lfm_verify_attn_3d_layout(const ggml_tensor* t,
                               bool v_transposed,
                               const ggml_tensor*& out_src,
                               int64_t& out_D,
                               int64_t& out_seq,
                               int64_t& out_nh) noexcept {
    out_src = nullptr;
    out_D = out_seq = out_nh = 0;
    if (!t || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] != 1) return false;
    const int64_t D = v_transposed ? t->ne[1] : t->ne[0];
    const int64_t S = v_transposed ? t->ne[0] : t->ne[1];
    const int64_t H = t->ne[2];
    const int64_t total = D * S * H;
    if (total <= 0) return false;

    auto is_float_type = [](ggml_type tp) noexcept {
        return tp == GGML_TYPE_F32 || tp == GGML_TYPE_F16 || tp == GGML_TYPE_BF16;
    };
    if (!is_float_type(t->type)) return false;

    const ggml_tensor* chain[16];
    int depth = 0;
    const ggml_tensor* cur = t;
    while (cur && (cur->op == GGML_OP_PERMUTE || cur->op == GGML_OP_TRANSPOSE ||
                   cur->op == GGML_OP_RESHAPE || cur->op == GGML_OP_CONT ||
                   cur->op == GGML_OP_CPY)) {
        if (depth >= 16) return false;
        if (!cur->src[0] || !is_float_type(cur->type) || !is_float_type(cur->src[0]->type)) {
            return false;
        }
        if (ggml_nelements(cur) != total || ggml_nelements(cur->src[0]) != total) return false;
        if (cur->op == GGML_OP_CPY || cur->op == GGML_OP_CONT) {
            if (cur->view_offs != 0 || !ggml_is_contiguous(cur)) return false;
        } else if (cur->op == GGML_OP_RESHAPE) {
            if (cur->view_offs != 0 || !ggml_is_contiguous(cur) || !ggml_is_contiguous(cur->src[0])) {
                return false;
            }
        } else if (cur->op == GGML_OP_PERMUTE || cur->op == GGML_OP_TRANSPOSE) {
            if (cur->view_offs != 0 || cur->type != cur->src[0]->type) return false;
        }
        chain[depth++] = cur;
        cur = cur->src[0];
    }
    if (!cur || !is_float_type(cur->type) || !ggml_is_contiguous(cur) || ggml_nelements(cur) != total) {
        return false;
    }

    // Fast O(depth) exact algebraic proof for standard affine chains:
    //   [shape-preserving CONT/CPY/RESHAPE]* -> [at most one PERMUTE/TRANSPOSE group -> contiguous base]
    //   -> [contiguous flat-index-preserving RESHAPE/CONT/CPY]* -> cur.
    // Any chain outside this form (e.g. RESHAPE after materialized PERMUTE/CONT) falls through
    // to full element-by-element verification so interior channel permutations can never slip past.
    {
        int perm_groups = 0;
        const ggml_tensor* perm_top = nullptr;
        bool algebraic_ok = true;
        for (int k = 0; k < depth; ++k) {
            const ggml_tensor* u = chain[k];
            if (u->op == GGML_OP_PERMUTE || u->op == GGML_OP_TRANSPOSE) {
                ++perm_groups;
                if (perm_groups > 1) {
                    algebraic_ok = false;
                    break;
                }
                perm_top = u;
                const ggml_tensor* base = u->src[0];
                int extra_skip = 0;
                while (!ggml_is_contiguous(base) && k + 1 + extra_skip < depth &&
                       (chain[k + 1 + extra_skip]->op == GGML_OP_PERMUTE ||
                        chain[k + 1 + extra_skip]->op == GGML_OP_TRANSPOSE)) {
                    base = chain[k + 1 + extra_skip]->src[0];
                    ++extra_skip;
                }
                if (!ggml_is_contiguous(base) || base->type != u->type) {
                    algebraic_ok = false;
                    break;
                }
                k += extra_skip;
            } else {
                // Before the permute group, require identical logical 4D shape so (c0,c1,c2,c3)
                // enters perm_top verbatim. After the permute group, require contiguous src so
                // flat linear indices are preserved identically to `cur`.
                if (perm_groups == 0) {
                    const ggml_tensor* src = u->src[0];
                    if (u->ne[0] != t->ne[0] || u->ne[1] != t->ne[1] ||
                        u->ne[2] != t->ne[2] || u->ne[3] != t->ne[3] ||
                        src->ne[0] != t->ne[0] || src->ne[1] != t->ne[1] ||
                        src->ne[2] != t->ne[2] || src->ne[3] != t->ne[3]) {
                        algebraic_ok = false;
                        break;
                    }
                } else if (!ggml_is_contiguous(u->src[0])) {
                    algebraic_ok = false;
                    break;
                }
            }
        }
        if (algebraic_ok) {
            bool exact = false;
            if (perm_groups == 0) {
                exact = v_transposed ? (S == 1 || (D == 1 && H == 1))
                                     : (S == 1 || H == 1);
            } else {
                const size_t es = ggml_type_size(perm_top->type);
                if (es != 0 &&
                    (perm_top->nb[0] % es) == 0 &&
                    (perm_top->nb[1] % es) == 0 &&
                    (perm_top->nb[2] % es) == 0) {
                    const int64_t st0 = static_cast<int64_t>(perm_top->nb[0] / es);
                    const int64_t st1 = static_cast<int64_t>(perm_top->nb[1] / es);
                    const int64_t st2 = static_cast<int64_t>(perm_top->nb[2] / es);
                    if (!v_transposed) {
                        exact = (D == 1 || st0 == 1) &&
                                (S == 1 || st1 == D * H) &&
                                (H == 1 || st2 == D);
                    } else {
                        exact = (S == 1 || st0 == D * H) &&
                                (D == 1 || st1 == 1) &&
                                (H == 1 || st2 == D);
                    }
                }
            }
            if (!exact) return false;
            out_src = cur;
            out_D = D;
            out_seq = S;
            out_nh = H;
            return true;
        }
    }

    // Complex materialized reshape/permute chain: prove full element-wise equivalence
    // exhaustively across every (d, s, h) coordinate; reject if too large to prove cheaply.
    constexpr int64_t kMaxExhaustiveElems = 262144;
    if (total > kMaxExhaustiveElems) return false;

    auto map_to_src_linear = [&](int64_t d, int64_t s, int64_t h, int64_t& out_lin) -> bool {
        int64_t c0 = v_transposed ? s : d;
        int64_t c1 = v_transposed ? d : s;
        int64_t c2 = h;
        int64_t c3 = 0;
        for (int k = 0; k < depth; ++k) {
            const ggml_tensor* u = chain[k];
            const ggml_tensor* src = u->src[0];
            if (u->op == GGML_OP_CONT || u->op == GGML_OP_CPY || u->op == GGML_OP_RESHAPE) {
                int64_t lin = c0 + u->ne[0] * (c1 + u->ne[1] * (c2 + u->ne[2] * c3));
                c0 = lin % src->ne[0]; lin /= src->ne[0];
                c1 = lin % src->ne[1]; lin /= src->ne[1];
                c2 = lin % src->ne[2]; lin /= src->ne[2];
                c3 = lin;
            } else if (u->op == GGML_OP_PERMUTE || u->op == GGML_OP_TRANSPOSE) {
                const ggml_tensor* base = src;
                int extra_skip = 0;
                while (!ggml_is_contiguous(base) && k + 1 + extra_skip < depth &&
                       (chain[k + 1 + extra_skip]->op == GGML_OP_PERMUTE ||
                        chain[k + 1 + extra_skip]->op == GGML_OP_TRANSPOSE)) {
                    base = chain[k + 1 + extra_skip]->src[0];
                    ++extra_skip;
                }
                if (!ggml_is_contiguous(base) || base->type != u->type) return false;
                const size_t es = ggml_type_size(base->type);
                if (es == 0) return false;
                const uint64_t boff = static_cast<uint64_t>(c0) * u->nb[0] +
                                      static_cast<uint64_t>(c1) * u->nb[1] +
                                      static_cast<uint64_t>(c2) * u->nb[2] +
                                      static_cast<uint64_t>(c3) * u->nb[3];
                if ((boff % es) != 0) return false;
                int64_t lin = static_cast<int64_t>(boff / es);
                if (lin < 0 || lin >= total) return false;
                c0 = lin % base->ne[0]; lin /= base->ne[0];
                c1 = lin % base->ne[1]; lin /= base->ne[1];
                c2 = lin % base->ne[2]; lin /= base->ne[2];
                c3 = lin;
                k += extra_skip;
            }
        }
        out_lin = c0 + cur->ne[0] * (c1 + cur->ne[1] * (c2 + cur->ne[2] * c3));
        return out_lin >= 0 && out_lin < total;
    };

    for (int64_t s = 0; s < S; ++s) {
        for (int64_t h = 0; h < H; ++h) {
            const int64_t base_exp = h * D + s * (D * H);
            for (int64_t d = 0; d < D; ++d) {
                int64_t got = -1;
                if (!map_to_src_linear(d, s, h, got) || got != base_exp + d) {
                    return false;
                }
            }
        }
    }

    out_src = cur;
    out_D = D;
    out_seq = S;
    out_nh = H;
    return true;
}

// Pure-topology backward match of one hybrid LFM2/LFM3 layer:
//   layer_out = ADD(inpL_mid, [ffn_post_norm(]SwiGLU(ln2(inpL_mid))[)])
//   inpL_mid  = ADD(inpL_prev, [attn_post_norm(](ShortConv | GQA_Attn)(ln1(inpL_prev))[)])
bool match_audio_lfm_layer_backward(ggml_cgraph* cg, int n_nodes,
                                    const ggml_tensor* layer_out,
                                    MatchedAudioLfmLayer& ly,
                                    const ggml_tensor*& out_prev_inp) {
    ly = MatchedAudioLfmLayer{};
    out_prev_inp = nullptr;
    if (!layer_out) return false;
    const ggml_tensor* add2 = ac_strip_reshape_cont(layer_out);
    if (!add2 || add2->op != GGML_OP_ADD || !add2->src[0] || !add2->src[1]) return false;

    auto try_match_ffn = [&](const ggml_tensor* ffn_node, const ggml_tensor* mid_cand) -> bool {
        const ggml_tensor* cur = ac_strip_reshape_cont(ffn_node);
        const ggml_tensor* pn_x = nullptr;
        const ggml_tensor* pn_w = nullptr;
        float pn_eps = 1e-5f;
        if (lfm_match_rmsnorm(cur, pn_x, pn_w, pn_eps)) {
            ly.ffn_post_w = pn_w;
            ly.ffn_post_eps = pn_eps;
            cur = pn_x;
        } else {
            ly.ffn_post_w = nullptr;
        }
        const ggml_tensor* down_in = nullptr;
        const ggml_tensor* down_b = nullptr;
        if (!ac_match_linear(cur, down_in, ly.ffn_down_w, down_b) || down_b != nullptr) return false;
        const ggml_tensor* glu = ac_strip_reshape_cont(down_in);
        const ggml_tensor* gate_node = nullptr;
        const ggml_tensor* up_node = nullptr;
        if (glu && glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
            glu->src[0] && glu->src[1]) {
            gate_node = glu->src[0];
            up_node = glu->src[1];
        } else if (glu && glu->op == GGML_OP_MUL && glu->src[0] && glu->src[1]) {
            const ggml_tensor* tmp = nullptr;
            if (ac_match_unary(glu->src[0], GGML_UNARY_OP_SILU, tmp)) {
                gate_node = tmp;
                up_node = glu->src[1];
            } else if (ac_match_unary(glu->src[1], GGML_UNARY_OP_SILU, tmp)) {
                gate_node = tmp;
                up_node = glu->src[0];
            } else {
                return false;
            }
        } else {
            return false;
        }
        const ggml_tensor *gx = nullptr, *ux = nullptr, *gb = nullptr, *ub = nullptr;
        if (!ac_match_linear(gate_node, gx, ly.ffn_gate_w, gb) || gb != nullptr) return false;
        if (!ac_match_linear(up_node, ux, ly.ffn_up_w, ub) || ub != nullptr) return false;
        if (gx != ux) return false;
        const ggml_tensor* ln2_in = nullptr;
        if (!lfm_match_rmsnorm(gx, ln2_in, ly.ln2_w, ly.ln2_eps)) return false;
        if (ac_strip_reshape_cont(ln2_in) != ac_strip_reshape_cont(mid_cand)) return false;
        ly.ffn_size = static_cast<uint32_t>(ly.ffn_gate_w->ne[1]);
        return ly.ffn_size > 0 && ly.ffn_up_w->ne[1] == ly.ffn_gate_w->ne[1] &&
               ly.ffn_down_w->ne[0] == ly.ffn_gate_w->ne[1];
    };

    const ggml_tensor* inpL_mid = nullptr;
    if (try_match_ffn(add2->src[1], add2->src[0])) {
        inpL_mid = add2->src[0];
    } else if (try_match_ffn(add2->src[0], add2->src[1])) {
        inpL_mid = add2->src[1];
    } else {
        return false;
    }

    const ggml_tensor* add1 = ac_strip_reshape_cont(inpL_mid);
    if (!add1 || add1->op != GGML_OP_ADD || !add1->src[0] || !add1->src[1]) return false;

    auto try_match_op = [&](const ggml_tensor* op_node, const ggml_tensor* prev_cand) -> bool {
        const ggml_tensor* cur = ac_strip_reshape_cont(op_node);
        const ggml_tensor* pn_x = nullptr;
        const ggml_tensor* pn_w = nullptr;
        float pn_eps = 1e-5f;
        if (lfm_match_rmsnorm(cur, pn_x, pn_w, pn_eps)) {
            ly.attn_post_w = pn_w;
            ly.attn_post_eps = pn_eps;
            cur = pn_x;
        } else {
            ly.attn_post_w = nullptr;
        }

        const ggml_tensor* out_in = nullptr;
        const ggml_tensor* out_w = nullptr;
        const ggml_tensor* out_b = nullptr;
        if (!ac_match_linear(cur, out_in, out_w, out_b) || out_b != nullptr) return false;
        const ggml_tensor* inner = ac_strip_reshape_cont(out_in);
        if (!inner) return false;

        // Branch 1: ShortConv -> MUL(c, reshape(SSM_CONV(reshape(CONCAT(state_in, CONT(TRANSPOSE(MUL(b, x))))), dw_w)))
        if (inner->op == GGML_OP_MUL && inner->src[0] && inner->src[1]) {
            auto match_sc_pair = [&](const ggml_tensor* c_cand, const ggml_tensor* conv_cand) -> bool {
                const ggml_tensor* sc_node = ac_strip_reshape_cont(conv_cand);
                if (!sc_node || sc_node->op != GGML_OP_SSM_CONV || !sc_node->src[0] || !sc_node->src[1]) {
                    return false;
                }
                const ggml_tensor* dw_w = ac_strip_reshape_cont(sc_node->src[1]);
                if (!ac_is_leaf(dw_w) || dw_w->ne[0] < 2 || dw_w->ne[0] > 8) return false;
                const ggml_tensor* bx_cat = ac_strip_reshape_cont(sc_node->src[0]);
                if (!bx_cat || bx_cat->op != GGML_OP_CONCAT || !bx_cat->src[0] || !bx_cat->src[1]) {
                    return false;
                }
                if (op_param_i32(bx_cat, 0) != 0 || bx_cat->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(bx_cat)) {
                    return false;
                }
                const ggml_tensor* st_in = ac_strip_reshape_cont(bx_cat->src[0]);
                if (!ac_is_leaf(st_in) || st_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(st_in)) {
                    return false;
                }
                const ggml_tensor* bx_t = ac_strip_reshape_cont(bx_cat->src[1]);
                if (!bx_t || bx_t->op != GGML_OP_TRANSPOSE || !bx_t->src[0]) return false;
                const ggml_tensor* bx_mul = ac_strip_reshape_cont(bx_t->src[0]);
                if (!bx_mul || bx_mul->op != GGML_OP_MUL || !bx_mul->src[0] || !bx_mul->src[1]) return false;
                const ggml_tensor* b_v = bx_mul->src[0];
                const ggml_tensor* x_v = bx_mul->src[1];
                const ggml_tensor* c_v = c_cand;
                if (b_v->op != GGML_OP_VIEW || c_v->op != GGML_OP_VIEW || x_v->op != GGML_OP_VIEW) return false;
                const ggml_tensor* bcx = b_v->src[0] ? b_v->src[0] : b_v->view_src;
                const ggml_tensor* c_root = c_v->src[0] ? c_v->src[0] : c_v->view_src;
                const ggml_tensor* x_root = x_v->src[0] ? x_v->src[0] : x_v->view_src;
                if (!bcx || bcx != c_root || bcx != x_root) return false;
                const ggml_tensor* pw1_in = nullptr;
                const ggml_tensor* pw1_w = nullptr;
                const ggml_tensor* pw1_b = nullptr;
                if (!ac_match_linear(bcx, pw1_in, pw1_w, pw1_b) || pw1_b != nullptr) return false;
                const int64_t H = out_w->ne[0];
                if (pw1_w->ne[0] != H || pw1_w->ne[1] != 3 * H || dw_w->ne[1] != H) return false;
                const int64_t d_conv = dw_w->ne[0] - 1;
                if (st_in->ne[0] != d_conv || st_in->ne[1] != H || st_in->ne[2] != 1 || st_in->ne[3] != 1) {
                    return false;
                }
                if (bx_cat->ne[1] != H || bx_cat->ne[2] != 1 || bx_cat->ne[3] != 1 ||
                    bx_cat->ne[0] <= d_conv) {
                    return false;
                }
                const int64_t sc_seq = bx_cat->ne[0] - d_conv;
                if (bcx->type != GGML_TYPE_F32 || !ggml_is_contiguous(bcx) ||
                    bcx->ne[0] != 3 * H || bcx->ne[1] != sc_seq || bcx->ne[2] != 1 || bcx->ne[3] != 1) {
                    return false;
                }
                const size_t row_b = ggml_row_size(bcx->type, H);
                auto check_bcx_view = [&](const ggml_tensor* v) -> bool {
                    if (!v || v->type != bcx->type) return false;
                    if (v->ne[0] != H || v->ne[1] != sc_seq || v->ne[2] != 1 || v->ne[3] != 1) {
                        return false;
                    }
                    if (v->nb[0] != bcx->nb[0]) return false;
                    if (sc_seq > 1 && v->nb[1] != bcx->nb[1]) return false;
                    return true;
                };
                if (!check_bcx_view(b_v) || !check_bcx_view(c_v) || !check_bcx_view(x_v)) {
                    return false;
                }
                if (bx_mul->ne[0] != H || bx_mul->ne[1] != sc_seq || bx_mul->ne[2] != 1 || bx_mul->ne[3] != 1) {
                    return false;
                }
                if (bx_t->ne[0] != sc_seq || bx_t->ne[1] != H || bx_t->ne[2] != 1 || bx_t->ne[3] != 1) {
                    return false;
                }
                if (conv_cand->ne[0] != H || conv_cand->ne[1] != sc_seq ||
                    conv_cand->ne[2] != 1 || conv_cand->ne[3] != 1) {
                    return false;
                }
                if (c_v->view_offs != row_b) return false;
                if (!((b_v->view_offs == 0 && x_v->view_offs == 2 * row_b) ||
                      (x_v->view_offs == 0 && b_v->view_offs == 2 * row_b))) {
                    return false;
                }
                const ggml_tensor* ln1_in = nullptr;
                if (!lfm_match_rmsnorm(pw1_in, ln1_in, ly.ln1_w, ly.ln1_eps)) return false;
                if (ac_strip_reshape_cont(ln1_in) != ac_strip_reshape_cont(prev_cand)) return false;

                ly.is_shortconv = true;
                ly.conv_pw1_w = pw1_w;
                ly.conv_dw_w = dw_w;
                ly.conv_pw2_w = out_w;
                ly.conv_kernel = static_cast<uint32_t>(dw_w->ne[0]);
                ly.state_in_conv = st_in;
                ly.state_out_conv = lfm_find_exact_state_out_view(
                    cg, n_nodes, bx_cat,
                    d_conv, H, 1, 1,
                    bx_cat->nb[0], bx_cat->nb[1], bx_cat->nb[2], bx_cat->nb[3],
                    static_cast<size_t>(sc_seq) * bx_cat->nb[0]);
                return true;
            };
            if (match_sc_pair(inner->src[0], inner->src[1]) || match_sc_pair(inner->src[1], inner->src[0])) {
                return true;
            }
        }

        // Branch 2: GQA Attention with optional per-head sigmoid gate
        const ggml_tensor* attn_core = inner;
        const ggml_tensor* gate_w_cand = nullptr;
        const ggml_tensor* gate_in_cand = nullptr;
        if (inner->op == GGML_OP_MUL && inner->src[0] && inner->src[1]) {
            auto match_gate = [&](const ggml_tensor* g_cand, const ggml_tensor* a_cand) -> bool {
                const ggml_tensor* sig_in = nullptr;
                if (!ac_match_unary(g_cand, GGML_UNARY_OP_SIGMOID, sig_in)) return false;
                const ggml_tensor* gx = nullptr;
                const ggml_tensor* gw = nullptr;
                const ggml_tensor* gb = nullptr;
                if (!ac_match_linear(sig_in, gx, gw, gb) || gb != nullptr) return false;
                gate_w_cand = gw;
                gate_in_cand = gx;
                attn_core = ac_strip_reshape_cont(a_cand);
                return true;
            };
            if (!match_gate(inner->src[1], inner->src[0]) && !match_gate(inner->src[0], inner->src[1])) {
                return false;
            }
        }

        // Match either FLASH_ATTN_EXT or manual PERMUTE(MUL_MAT(V_t, SOFT_MAX(MUL_MAT(K_p, Q_p), mask, scale)))
        const ggml_tensor* q_perm = nullptr;
        const ggml_tensor* k_perm = nullptr;
        const ggml_tensor* v_perm = nullptr;
        const ggml_tensor* kq_mask = nullptr;
        float attn_scale = 0.0f;
        bool manual_v_transposed = false;

        if (attn_core && attn_core->op == GGML_OP_FLASH_ATTN_EXT &&
            attn_core->src[0] && attn_core->src[1] && attn_core->src[2]) {
            if (attn_core->src[4] != nullptr) return false; // Attention sinks unsupported here
            const float max_bias = ac_op_f32(attn_core, 1);
            const float logit_softcap = ac_op_f32(attn_core, 2);
            if (max_bias != 0.0f || logit_softcap != 0.0f) return false;
            q_perm = attn_core->src[0];
            k_perm = attn_core->src[1];
            v_perm = attn_core->src[2];
            kq_mask = attn_core->src[3];
            attn_scale = ac_op_f32(attn_core, 0);
        } else if (attn_core && attn_core->op == GGML_OP_PERMUTE && attn_core->src[0]) {
            const ggml_tensor* kqv = ac_strip_reshape_cont(attn_core->src[0]);
            if (!kqv || kqv->op != GGML_OP_MUL_MAT || !kqv->src[0] || !kqv->src[1]) return false;
            v_perm = kqv->src[0];
            manual_v_transposed = true;
            const ggml_tensor* sm = ac_strip_reshape_cont(kqv->src[1]);
            if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0]) return false;
            if (sm->src[2] != nullptr || ac_op_f32(sm, 1) != 0.0f) return false;
            kq_mask = sm->src[1];
            attn_scale = ac_op_f32(sm, 0);
            const ggml_tensor* kq = ac_strip_reshape_cont(sm->src[0]);
            if (!kq || kq->op != GGML_OP_MUL_MAT || !kq->src[0] || !kq->src[1]) return false;
            k_perm = kq->src[0];
            q_perm = kq->src[1];
        } else {
            return false;
        }
        if (!(attn_scale > 0.0f && std::isfinite(attn_scale))) return false;

        const ggml_tensor* q_rope = nullptr;
        const ggml_tensor* k_top = nullptr;
        const ggml_tensor* v_top = nullptr;
        int64_t q_D = 0, q_S = 0, q_nh = 0;
        int64_t k_D = 0, k_S = 0, k_nh = 0;
        int64_t v_D = 0, v_S = 0, v_nh = 0;
        if (!lfm_verify_attn_3d_layout(q_perm, false, q_rope, q_D, q_S, q_nh)) return false;
        if (!lfm_verify_attn_3d_layout(k_perm, false, k_top, k_D, k_S, k_nh)) return false;
        if (!lfm_verify_attn_3d_layout(v_perm, manual_v_transposed, v_top, v_D, v_S, v_nh)) return false;
        if (q_D != k_D || q_D != v_D || k_S != v_S || k_nh != v_nh) return false;
        if (attn_core->op == GGML_OP_FLASH_ATTN_EXT) {
            if (attn_core->ne[0] != q_D || attn_core->ne[1] != q_nh ||
                attn_core->ne[2] != q_S || attn_core->ne[3] != 1) {
                return false;
            }
        } else if (attn_core->op == GGML_OP_PERMUTE) {
            const size_t es = ggml_type_size(attn_core->type);
            if (es == 0 || attn_core->view_offs != 0 ||
                attn_core->ne[0] != q_D || attn_core->ne[1] != q_nh ||
                attn_core->ne[2] != q_S || attn_core->ne[3] != 1 ||
                attn_core->nb[0] != es ||
                (q_nh > 1 && attn_core->nb[1] != static_cast<size_t>(q_D * q_S) * es) ||
                (q_S > 1 && attn_core->nb[2] != static_cast<size_t>(q_D) * es)) {
                return false;
            }
        }

        // Optional streaming KV concat(state_in_{k,v}, new_{k,v}, dim=1)
        const ggml_tensor* st_in_k = nullptr;
        const ggml_tensor* st_in_v = nullptr;
        const ggml_tensor* st_out_k = nullptr;
        const ggml_tensor* st_out_v = nullptr;
        uint32_t kv_prefix = 0;
        const ggml_tensor* k_rope = k_top;
        const ggml_tensor* v_lin = v_top;
        if (k_top->op == GGML_OP_CONCAT && v_top->op == GGML_OP_CONCAT &&
            k_top->src[0] && k_top->src[1] && v_top->src[0] && v_top->src[1]) {
            if (op_param_i32(k_top, 0) != 1 || op_param_i32(v_top, 0) != 1) return false;
            if (k_top->type != GGML_TYPE_F32 || v_top->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(k_top) || !ggml_is_contiguous(v_top)) {
                return false;
            }
            st_in_k = ac_strip_reshape_cont(k_top->src[0]);
            st_in_v = ac_strip_reshape_cont(v_top->src[0]);
            if (!ac_is_leaf(st_in_k) || !ac_is_leaf(st_in_v)) return false;
            if (st_in_k->type != GGML_TYPE_F32 || st_in_v->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(st_in_k) || !ggml_is_contiguous(st_in_v)) {
                return false;
            }
            if (st_in_k->ne[1] != st_in_v->ne[1] || st_in_k->ne[0] != st_in_v->ne[0] ||
                st_in_k->ne[2] != 1 || st_in_k->ne[3] != 1 ||
                st_in_v->ne[2] != 1 || st_in_v->ne[3] != 1) {
                return false;
            }
            if (k_top->ne[0] != st_in_k->ne[0] || v_top->ne[0] != st_in_v->ne[0] ||
                k_top->ne[1] != v_top->ne[1] || k_top->ne[1] <= st_in_k->ne[1] ||
                k_top->ne[2] != 1 || k_top->ne[3] != 1 ||
                v_top->ne[2] != 1 || v_top->ne[3] != 1) {
                return false;
            }
            kv_prefix = static_cast<uint32_t>(st_in_k->ne[1]);
            const int64_t kv_new_s = k_top->ne[1] - st_in_k->ne[1];
            st_out_k = lfm_find_exact_state_out_view(
                cg, n_nodes, k_top,
                st_in_k->ne[0], st_in_k->ne[1], 1, 1,
                k_top->nb[0], k_top->nb[1], k_top->nb[2], k_top->nb[3],
                static_cast<size_t>(kv_new_s) * k_top->nb[1]);
            st_out_v = lfm_find_exact_state_out_view(
                cg, n_nodes, v_top,
                st_in_v->ne[0], st_in_v->ne[1], 1, 1,
                v_top->nb[0], v_top->nb[1], v_top->nb[2], v_top->nb[3],
                static_cast<size_t>(kv_new_s) * v_top->nb[1]);
            k_rope = ac_strip_reshape_cont(k_top->src[1]);
            v_lin = ac_strip_reshape_cont(v_top->src[1]);
        }

        if (!q_rope || q_rope->op != GGML_OP_ROPE || !k_rope || k_rope->op != GGML_OP_ROPE) return false;
        if (q_rope->src[1] != k_rope->src[1]) return false;
        auto parse_rope = [](const ggml_tensor* rn) -> RopeOpSpec {
            RopeOpSpec s;
            s.pos = rn->src[1];
            s.freq_factors = rn->src[2];
            s.n_dims = op_param_i32(rn, 1);
            s.mode = op_param_i32(rn, 2);
            s.n_ctx_orig = op_param_i32(rn, 4);
            s.freq_base = op_param_f32(rn, 5);
            s.freq_scale = op_param_f32(rn, 6);
            s.ext_factor = op_param_f32(rn, 7);
            s.attn_factor = op_param_f32(rn, 8);
            s.beta_fast = op_param_f32(rn, 9);
            s.beta_slow = op_param_f32(rn, 10);
            return s;
        };
        RopeOpSpec rspec = parse_rope(q_rope);
        RopeOpSpec k_rspec = parse_rope(k_rope);
        if (!lfm_rope_specs_equal(rspec, k_rspec)) return false;
        if ((rspec.mode & GGML_ROPE_TYPE_NEOX) == 0 || rspec.freq_factors != nullptr) return false;

        const ggml_tensor *qn_x = nullptr, *qn_w = nullptr, *kn_x = nullptr, *kn_w = nullptr;
        float qn_eps = 1e-5f, kn_eps = 1e-5f;
        if (!lfm_match_rmsnorm(q_rope->src[0], qn_x, qn_w, qn_eps)) return false;
        if (!lfm_match_rmsnorm(k_rope->src[0], kn_x, kn_w, kn_eps)) return false;
        // BidirAttentionConfig uses a single shared qk_norm_eps; fall back if Q/K eps differ.
        if (lfm_f32_bits(qn_eps) != lfm_f32_bits(kn_eps)) return false;

        const ggml_tensor *qx = nullptr, *qw = nullptr, *qb = nullptr;
        const ggml_tensor *kx = nullptr, *kw = nullptr, *kb = nullptr;
        const ggml_tensor *vx = nullptr, *vw = nullptr, *vb = nullptr;
        if (!ac_match_linear(qn_x, qx, qw, qb) || qb != nullptr) return false;
        if (!ac_match_linear(kn_x, kx, kw, kb) || kb != nullptr) return false;
        if (!ac_match_linear(v_lin, vx, vw, vb) || vb != nullptr) return false;
        if (qx != kx || qx != vx) return false;
        if (gate_w_cand && gate_in_cand != qx) return false;

        const ggml_tensor* ln1_in = nullptr;
        if (!lfm_match_rmsnorm(qx, ln1_in, ly.ln1_w, ly.ln1_eps)) return false;
        if (ac_strip_reshape_cont(ln1_in) != ac_strip_reshape_cont(prev_cand)) return false;

        const uint32_t d_head = static_cast<uint32_t>(qn_w->ne[0]);
        if (d_head == 0 || (d_head % 16u) != 0 || kn_w->ne[0] != d_head) return false;
        if (rspec.n_dims != static_cast<int32_t>(d_head)) return false;
        const uint32_t q_dim = static_cast<uint32_t>(qw->ne[1]);
        const uint32_t kv_dim = static_cast<uint32_t>(kw->ne[1]);
        if (q_dim % d_head != 0 || kv_dim % d_head != 0 || vw->ne[1] != kv_dim) return false;
        if (st_in_k && st_in_k->ne[0] != static_cast<int64_t>(kv_dim)) return false;
        const uint32_t n_heads = q_dim / d_head;
        const uint32_t n_kv_heads = kv_dim / d_head;
        if (n_heads == 0 || n_kv_heads == 0 || (n_heads % n_kv_heads) != 0) return false;
        if (q_D != static_cast<int64_t>(d_head) || q_nh != static_cast<int64_t>(n_heads) ||
            k_nh != static_cast<int64_t>(n_kv_heads) ||
            k_S != static_cast<int64_t>(kv_prefix) + q_S) {
            return false;
        }
        if (q_rope->ne[0] != q_D || q_rope->ne[1] != q_nh || q_rope->ne[2] != q_S || q_rope->ne[3] != 1) {
            return false;
        }
        if (k_rope->ne[0] != q_D || k_rope->ne[1] != k_nh || k_rope->ne[2] != q_S || k_rope->ne[3] != 1) {
            return false;
        }
        if (gate_w_cand && static_cast<uint32_t>(gate_w_cand->ne[1]) != n_heads) return false;

        ly.is_shortconv = false;
        ly.q_w = qw;
        ly.k_w = kw;
        ly.v_w = vw;
        ly.o_w = out_w;
        ly.q_norm_w = qn_w;
        ly.k_norm_w = kn_w;
        ly.qk_norm_eps = qn_eps;
        ly.attn_gate_w = gate_w_cand;
        ly.state_in_k = st_in_k;
        ly.state_in_v = st_in_v;
        ly.state_out_k = st_out_k;
        ly.state_out_v = st_out_v;
        ly.positions = rspec.pos;
        ly.kq_mask = kq_mask;
        ly.rope = rspec;
        ly.attn_scale = attn_scale;
        ly.n_heads = n_heads;
        ly.n_kv_heads = n_kv_heads;
        ly.head_dim = d_head;
        ly.kv_prefix = kv_prefix;
        return true;
    };

    if (try_match_op(add1->src[1], add1->src[0])) {
        out_prev_inp = add1->src[0];
        return true;
    }
    if (try_match_op(add1->src[0], add1->src[1])) {
        out_prev_inp = add1->src[1];
        return true;
    }
    return false;
}

// Helper: stage a 2D weight tensor (or a single 2D slice `slice_e` of a 3D weight tensor)
// into a 64-aligned N_pad buffer in `pad_blobs` (handling both in-place repacked Q8_0 / DQ2 and BF16/F16/F32).
bool lfm_stage_padded_weight_slice(BufferContext* wbuf, const ggml_tensor* t, uint32_t slice_e,
                                   uint32_t N_pad, uint8_t pad_tag,
                                   std::vector<uint8_t>& pad_buf, uint64_t& pad_cur,
                                   WhisperPackedMat& out_mat) {
    if (!wbuf || !t || N_pad == 0 || (N_pad % 16u) != 0) return false;
    const uint32_t K = static_cast<uint32_t>(t->ne[0]);
    const uint32_t N = static_cast<uint32_t>(t->ne[1]);
    const uint32_t E = static_cast<uint32_t>(std::max<int64_t>(1, t->ne[2]));
    if (slice_e >= E || N > N_pad || K == 0) return false;

    auto append_aligned = [&](const void* data, size_t nbytes) -> uint64_t {
        pad_cur = align_up_sz(static_cast<size_t>(pad_cur), 256u);
        const uint64_t off = pad_cur;
        if (pad_buf.size() < off + nbytes) pad_buf.resize(static_cast<size_t>(off + nbytes), 0u);
        if (data && nbytes > 0) std::memcpy(pad_buf.data() + off, data, nbytes);
        pad_cur += nbytes;
        return off;
    };

    const uint64_t src_off = wbuf->offset_of(t);
    RepackedTensorInfo rmeta{};
    bool is_repacked = false;
    {
        std::lock_guard<std::mutex> lk(wbuf->mu);
        auto rit = wbuf->repacked_map.find(src_off);
        if (rit != wbuf->repacked_map.end() && rit->second.K == K && rit->second.N == N && rit->second.E == E) {
            rmeta = rit->second;
            is_repacked = true;
        }
    }

    out_mat = WhisperPackedMat{};
    out_mat.K = K;
    out_mat.N_orig = N;
    out_mat.N_pad = N_pad;
    out_mat.weight_tag = pad_tag;

    // Fast lossless W8-g32 direct slice copy + zero-row pad (zero re-quantization!)
    if (is_repacked && rmeta.weight_bits == 8u && rmeta.group_size == 32u &&
        rmeta.sym_zp_bf16 == kSymZpQ8_0 && !rmeta.moe_sliced.enabled()) {
        const uint64_t slice_base_w = rmeta.w_offset + static_cast<uint64_t>(slice_e) * rmeta.expert_stride;
        const uint64_t slice_base_q = rmeta.q_offset + static_cast<uint64_t>(slice_e) * rmeta.expert_stride;
        const size_t w_orig_b = static_cast<size_t>(N) * K;
        const size_t w_pad_b = static_cast<size_t>(N_pad) * K;
        const size_t q_orig_b = static_cast<size_t>(N) * (K / 32u) * sizeof(uint16_t);
        const size_t q_pad_b = static_cast<size_t>(N_pad) * (K / 32u) * sizeof(uint16_t);
        std::vector<uint8_t> wb(w_pad_b, 128u);
        std::vector<uint8_t> qb(q_pad_b, 0u);
        wbuf->read_raw(slice_base_w, wb.data(), w_orig_b);
        wbuf->read_raw(slice_base_q, qb.data(), q_orig_b);
        out_mat.is_dq2 = true;
        out_mat.weight_bits = 8u;
        out_mat.group_size = 32u;
        out_mat.sym_zp_bf16 = kSymZpQ8_0;
        out_mat.w_offset = append_aligned(wb.data(), wb.size());
        out_mat.q_offset = append_aligned(qb.data(), qb.size());
        return true;
    }

    // Native BF16 direct slice copy + zero-row pad
    if (!is_repacked && t->type == GGML_TYPE_BF16) {
        const size_t slice_b = static_cast<size_t>(N) * K * sizeof(uint16_t);
        std::vector<uint16_t> bf(static_cast<size_t>(N_pad) * K, 0u);
        wbuf->read_raw(src_off + static_cast<uint64_t>(slice_e) * slice_b, bf.data(), slice_b);
        out_mat.is_dq2 = false;
        out_mat.w_offset = append_aligned(bf.data(), bf.size() * sizeof(uint16_t));
        return true;
    }

    // Generic fallback: dequantize slice to F32 -> BF16 padded [N_pad, K]
    auto all_f32 = fetch_tensor_as_f32_flat(t);
    const size_t slice_elems = static_cast<size_t>(N) * K;
    if (all_f32.size() < static_cast<size_t>(slice_e + 1u) * slice_elems) return false;
    std::vector<uint16_t> bf(static_cast<size_t>(N_pad) * K, 0u);
    f32_to_bf16_vec(all_f32.data() + static_cast<size_t>(slice_e) * slice_elems, bf.data(), slice_elems);
    out_mat.is_dq2 = false;
    out_mat.w_offset = append_aligned(bf.data(), bf.size() * sizeof(uint16_t));
    return true;
}

// Helper: find pos state_in / state_out pair: OUTPUT SCALE(state_in_pos, scale=1, bias=S)
void lfm_find_pos_state(ggml_cgraph* cg, int n_nodes, uint32_t S,
                        const ggml_tensor*& out_pos_in, const ggml_tensor*& out_pos_out) {
    out_pos_in = out_pos_out = nullptr;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cg, i);
        if (!n || (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) continue;
        if (n->op == GGML_OP_SCALE && n->ne[0] == 1 && n->ne[1] == 1 && n->src[0] && ac_is_leaf(n->src[0])) {
            const float sc = ac_op_f32(n, 0);
            const float bi = ac_op_f32(n, 1);
            if (std::fabs(sc - 1.0f) < 1e-6f && std::fabs(bi - static_cast<float>(S)) < 1e-3f) {
                out_pos_in = n->src[0];
                out_pos_out = n;
                return;
            }
        }
    }
}

// Helper: emit a single linear projection from a WhisperPackedMat with optional bias in kTagLfmAux
void lfm_emit_linear(MultiCoreCmdBuffer& cmd, uint32_t M_rows,
                     uint64_t in_off, uint64_t out_off,
                     const WhisperPackedMat& mat,
                     uint8_t tag_act, uint8_t tag_aux,
                     uint64_t b_off, bool has_b,
                     const std::function<uint16_t()>& take_msg,
                     MatMulPostAct post_act = MatMulPostAct::None) {
    if (mat.is_dq2) {
        Dq2MatMulConfig mm;
        mm.M = M_rows;
        mm.K = mat.K;
        mm.N = mat.N_pad;
        mm.group_size = mat.group_size;
        mm.weight_bits = mat.weight_bits;
        mm.weight_signed = false;
        mm.sym_zp_bf16 = mat.sym_zp_bf16;
        mm.tag_input = tag_act;
        mm.offset_input = in_off;
        mm.tag_output = tag_act;
        mm.offset_output = out_off;
        mm.tag_weight = mat.weight_tag;
        mm.offset_weight = mat.w_offset;
        mm.offset_weight_hi = mat.w_hi_offset;
        mm.tag_scale_zp = mat.weight_tag;
        mm.offset_scale_zp = mat.q_offset;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(take_msg());
        if (has_b) {
            BiasAddConfig ba;
            ba.M = M_rows;
            ba.N = mat.N_pad;
            ba.tag_input = tag_act;
            ba.offset_input = out_off;
            ba.tag_bias = tag_aux;
            ba.offset_bias = b_off;
            ba.tag_output = tag_act;
            ba.offset_output = out_off;
            ba.emit_end_barrier = true;
            ba.barrier_msg_id = take_msg();
            emit_bias_add_4core(cmd, ba);
        }
        if (post_act == MatMulPostAct::GeluTanh || post_act == MatMulPostAct::GeluErf) {
            GeluConfig gc;
            gc.M = M_rows;
            gc.N = mat.N_pad;
            gc.gelu_erf = (post_act == MatMulPostAct::GeluErf);
            gc.tag_input = tag_act;
            gc.tag_output = tag_act;
            gc.offset_input = out_off;
            gc.offset_output = out_off;
            gc.emit_end_barrier = true;
            gc.barrier_msg_id = take_msg();
            emit_gelu_4core(cmd, gc);
        }
    } else {
        Bf16MatMulConfig mm;
        mm.M = M_rows;
        mm.K = mat.K;
        mm.N = mat.N_pad;
        mm.tag_input = tag_act;
        mm.offset_input = in_off;
        mm.tag_output = tag_act;
        mm.offset_output = out_off;
        mm.tag_weight = mat.weight_tag;
        mm.offset_weight = mat.w_offset;
        mm.has_bias = has_b;
        mm.tag_bias = tag_aux;
        mm.offset_bias = b_off;
        mm.post_act = post_act;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(take_msg());
    }
}

// Helper: emit N hybrid LFM2/LFM3 layers into `cmd` (with automatic 350k BDC chunk flush on 1-core).
void lfm_emit_layers(BareRuntime& rt, bool mmap,
                     MultiCoreCmdBuffer& cmd, std::vector<detail::StaticProgram>& out_progs,
                     const std::vector<MatchedAudioLfmLayer>& layers,
                     const AudioLfmModelSlab& slab, const BufferContext* wbuf,
                     uint32_t S, uint32_t H, uint32_t kv_bucket,
                     uint8_t tag_act, uint8_t tag_aux, uint8_t tag_state, uint8_t tag_dyn,
                     uint64_t off_hidden, uint64_t off_norm, uint64_t off_bcx,
                     uint64_t off_q, uint64_t off_k, uint64_t off_v,
                     uint64_t off_gate, uint64_t off_k_scr, uint64_t off_v_scr,
                     uint64_t off_attn_out, uint64_t off_proj_tmp,
                     uint64_t off_ffn_gate, uint64_t off_ffn_up,
                     uint64_t off_rope_cos, uint64_t off_rope_sin, uint64_t off_mask,
                     const std::vector<uint64_t>& conv_state_offs,
                     const std::vector<uint64_t>& k_state_offs,
                     const std::vector<uint64_t>& v_state_offs,
                     const std::function<uint16_t()>& take_msg) {
    (void)kv_bucket;
    auto maybe_flush = [&]() {
        bool exceed = false;
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            if (cmd.core(c).bdc_cmd_count() >= 350000u ||
                cmd.core(c).gdma_cmd_count() >= 350000u) {
                exceed = true;
                break;
            }
        }
        if (exceed) {
            cmd.finalize();
            out_progs.push_back(detail::StaticProgram::upload(rt, cmd, mmap));
            cmd = MultiCoreCmdBuffer(rt.topology());
            cmd.emit_all_cores_barrier(take_msg());
        }
    };

    for (size_t il = 0; il < layers.size(); ++il) {
        const auto& ly = layers[il];
        const auto& lo = slab.layer_offs[il];

        // 1. Pre-operator RMSNorm
        {
            RmsNormConfig rn;
            rn.M = S;
            rn.hidden = H;
            rn.eps = ly.ln1_eps;
            rn.has_weight = true;
            rn.tag_input = tag_act;
            rn.offset_input = off_hidden;
            rn.tag_weight = tag_aux;
            rn.offset_weight = lo.ln1_w;
            rn.tag_output = tag_act;
            rn.offset_output = off_norm;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, rn);
        }

        if (ly.is_shortconv) {
            lfm_emit_linear(cmd, S, off_norm, off_bcx,
                            find_whisper_mat(slab.wslab, wbuf, ly.conv_pw1_w),
                            tag_act, tag_aux, 0ULL, false, take_msg);
            GatedShortConvConfig sc;
            sc.hidden = H;
            sc.conv_kernel = ly.conv_kernel;
            sc.n_seqs = 1u;
            sc.n_seq_tokens = S;
            sc.has_state = true;
            sc.tag_act = tag_act;
            sc.offset_bcx = off_bcx;
            sc.offset_out = off_attn_out;
            sc.tag_weights = tag_aux;
            sc.offset_conv_w = lo.conv_dw_w;
            sc.conv_w_role = PatchRole::None;
            sc.tag_conv_state = tag_state;
            sc.offset_conv_state = conv_state_offs[il];
            sc.conv_state_slot_stride = 0ULL;
            sc.conv_state_role = PatchRole::None;
            sc.emit_end_barrier = true;
            sc.barrier_msg_id = take_msg();
            emit_gated_shortconv_4core(cmd, sc);

            lfm_emit_linear(cmd, S, off_attn_out, off_proj_tmp,
                            find_whisper_mat(slab.wslab, wbuf, ly.conv_pw2_w),
                            tag_act, tag_aux, 0ULL, false, take_msg);
        } else {
            const auto& qm = find_whisper_mat(slab.wslab, wbuf, ly.q_w);
            const auto& km = find_whisper_mat(slab.wslab, wbuf, ly.k_w);
            const auto& vm = find_whisper_mat(slab.wslab, wbuf, ly.v_w);
            const bool has_gate = (ly.attn_gate_w != nullptr);
            const WhisperPackedMat* gm_ptr = nullptr;
            if (has_gate) {
                gm_ptr = lo.has_padded_gate ? &lo.attn_gate_mat
                                            : &find_whisper_mat(slab.wslab, wbuf, ly.attn_gate_w);
            }

            if (qm.is_dq2 && km.is_dq2 && vm.is_dq2 && (!has_gate || gm_ptr->is_dq2)) {
                Dq2MultiMatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.tag_input = tag_act;
                mm.offset_input = off_norm;
                mm.emit_barriers = false;
                auto add_p = [&](const WhisperPackedMat& m, uint64_t dst_off) {
                    Dq2MultiProjSpec pr;
                    pr.N = m.N_pad;
                    pr.group_size = m.group_size;
                    pr.weight_bits = m.weight_bits;
                    pr.weight_signed = false;
                    pr.sym_zp_bf16 = m.sym_zp_bf16;
                    pr.tag_output = tag_act;
                    pr.offset_output = dst_off;
                    pr.tag_weight = m.weight_tag;
                    pr.offset_weight = m.w_offset;
                    pr.offset_weight_hi = m.w_hi_offset;
                    pr.tag_scale_zp = m.weight_tag;
                    pr.offset_scale_zp = m.q_offset;
                    mm.projs.push_back(pr);
                };
                add_p(qm, off_q);
                add_p(km, off_k);
                add_p(vm, off_v);
                if (has_gate) add_p(*gm_ptr, off_gate);
                emit_dq2_multi_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            } else {
                lfm_emit_linear(cmd, S, off_norm, off_q, qm, tag_act, tag_aux, 0ULL, false, take_msg);
                lfm_emit_linear(cmd, S, off_norm, off_k, km, tag_act, tag_aux, 0ULL, false, take_msg);
                lfm_emit_linear(cmd, S, off_norm, off_v, vm, tag_act, tag_aux, 0ULL, false, take_msg);
                if (has_gate) {
                    lfm_emit_linear(cmd, S, off_norm, off_gate, *gm_ptr, tag_act, tag_aux, 0ULL, false, take_msg);
                }
            }

            BidirAttentionConfig ba;
            ba.S = S;
            ba.n_heads = ly.n_heads;
            ba.n_kv_heads = ly.n_kv_heads;
            ba.head_dim = ly.head_dim;
            ba.rotary_dim = ly.head_dim;
            ba.attn_scale = ly.attn_scale;
            ba.qkv_planar = true;
            ba.apply_rope = true;
            ba.rope_interleaved = false;
            ba.qk_norm = BidirNormKind::RmsNorm;
            ba.qk_norm_eps = ly.qk_norm_eps;
            ba.tag_act = tag_act;
            ba.offset_q = off_q;
            ba.offset_k = off_k;
            ba.offset_v = off_v;
            ba.offset_k_scratch = off_k_scr;
            ba.offset_v_scratch = off_v_scr;
            ba.offset_out = off_attn_out;
            ba.tag_qk_norm_w = tag_aux;
            ba.offset_q_norm_w = lo.q_nw;
            ba.offset_k_norm_w = lo.k_nw;
            ba.tag_rope_mask = tag_dyn;
            ba.offset_rope_cos = off_rope_cos;
            ba.offset_rope_sin = off_rope_sin;
            ba.offset_attn_mask = off_mask;
            ba.kv_prefix = ly.kv_prefix;
            ba.write_kv_state_out = (ly.kv_prefix > 0u && ly.state_out_k != nullptr && ly.state_out_v != nullptr);
            ba.tag_kv_state = tag_state;
            ba.offset_k_state_in = k_state_offs[il];
            ba.offset_v_state_in = v_state_offs[il];
            ba.offset_k_state_out = k_state_offs[il];
            ba.offset_v_state_out = v_state_offs[il];
            ba.has_attn_gate = has_gate;
            ba.offset_attn_gate = off_gate;
            ba.attn_gate_stride = has_gate ? gm_ptr->N_pad : 0u;
            ba.emit_end_barrier = true;
            ba.kv_ready_msg_id = take_msg();
            ba.barrier_msg_id = take_msg();
            emit_bidir_attention_4core(cmd, ba);

            lfm_emit_linear(cmd, S, off_attn_out, off_proj_tmp,
                            find_whisper_mat(slab.wslab, wbuf, ly.o_w),
                            tag_act, tag_aux, 0ULL, false, take_msg);
        }

        // Optional post-operator RMSNorm (sandwich norm)
        if (ly.attn_post_w) {
            RmsNormConfig pn;
            pn.M = S;
            pn.hidden = H;
            pn.eps = ly.attn_post_eps;
            pn.has_weight = true;
            pn.tag_input = tag_act;
            pn.offset_input = off_proj_tmp;
            pn.tag_weight = tag_aux;
            pn.offset_weight = lo.attn_post_w;
            pn.tag_output = tag_act;
            pn.offset_output = off_proj_tmp;
            pn.emit_end_barrier = true;
            pn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, pn);
        }

        // Residual Add 1 + FFN Pre-Norm
        {
            ResidualRmsNormConfig rr;
            rr.M = S;
            rr.hidden = H;
            rr.eps = ly.ln2_eps;
            rr.tag_a = tag_act;
            rr.offset_a = off_hidden;
            rr.tag_b = tag_act;
            rr.offset_b = off_proj_tmp;
            rr.tag_weight = tag_aux;
            rr.offset_weight = lo.ln2_w;
            rr.tag_hidden_out = tag_act;
            rr.offset_hidden_out = off_hidden;
            rr.tag_norm_out = tag_act;
            rr.offset_norm_out = off_norm;
            rr.emit_end_barrier = true;
            rr.barrier_msg_id = take_msg();
            emit_residual_rmsnorm_4core(cmd, rr);
        }

        // SwiGLU FFN
        {
            const auto& gm = find_whisper_mat(slab.wslab, wbuf, ly.ffn_gate_w);
            const auto& um = find_whisper_mat(slab.wslab, wbuf, ly.ffn_up_w);
            const auto& dm = find_whisper_mat(slab.wslab, wbuf, ly.ffn_down_w);
            if (gm.is_dq2 && um.is_dq2) {
                Dq2MultiMatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.tag_input = tag_act;
                mm.offset_input = off_norm;
                mm.emit_barriers = false;
                auto add_p = [&](const WhisperPackedMat& m, uint64_t dst_off) {
                    Dq2MultiProjSpec pr;
                    pr.N = m.N_pad;
                    pr.group_size = m.group_size;
                    pr.weight_bits = m.weight_bits;
                    pr.weight_signed = false;
                    pr.sym_zp_bf16 = m.sym_zp_bf16;
                    pr.tag_output = tag_act;
                    pr.offset_output = dst_off;
                    pr.tag_weight = m.weight_tag;
                    pr.offset_weight = m.w_offset;
                    pr.offset_weight_hi = m.w_hi_offset;
                    pr.tag_scale_zp = m.weight_tag;
                    pr.offset_scale_zp = m.q_offset;
                    mm.projs.push_back(pr);
                };
                add_p(gm, off_ffn_gate);
                add_p(um, off_ffn_up);
                emit_dq2_multi_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            } else {
                lfm_emit_linear(cmd, S, off_norm, off_ffn_gate, gm, tag_act, tag_aux, 0ULL, false, take_msg);
                lfm_emit_linear(cmd, S, off_norm, off_ffn_up, um, tag_act, tag_aux, 0ULL, false, take_msg);
            }
            SwiGluConfig sg;
            sg.M = S;
            sg.ffn_size = ly.ffn_size;
            sg.act = GluAct::Silu;
            sg.tag_gate = tag_act;
            sg.offset_gate = off_ffn_gate;
            sg.tag_up = tag_act;
            sg.offset_up = off_ffn_up;
            sg.tag_output = tag_act;
            sg.offset_output = off_ffn_gate;
            sg.emit_end_barrier = true;
            sg.barrier_msg_id = take_msg();
            emit_swiglu_4core(cmd, sg);

            lfm_emit_linear(cmd, S, off_ffn_gate, off_proj_tmp, dm, tag_act, tag_aux, 0ULL, false, take_msg);
        }

        // Optional post-FFN RMSNorm (sandwich norm)
        if (ly.ffn_post_w) {
            RmsNormConfig pn;
            pn.M = S;
            pn.hidden = H;
            pn.eps = ly.ffn_post_eps;
            pn.has_weight = true;
            pn.tag_input = tag_act;
            pn.offset_input = off_proj_tmp;
            pn.tag_weight = tag_aux;
            pn.offset_weight = lo.ffn_post_w;
            pn.tag_output = tag_act;
            pn.offset_output = off_proj_tmp;
            pn.emit_end_barrier = true;
            pn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, pn);
        }

        // Residual Add 2
        {
            ResidualAddConfig ra;
            ra.M = S;
            ra.hidden = H;
            ra.tag_a = tag_act;
            ra.offset_a = off_hidden;
            ra.tag_b = tag_act;
            ra.offset_b = off_proj_tmp;
            ra.tag_output = tag_act;
            ra.offset_output = off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = take_msg();
            emit_residual_add_4core(cmd, ra);
        }

        maybe_flush();
    }
}

// ----------------------------------------------------------------------------
// 8a. Streaming Conv2D/DW2D Stem + Hybrid ShortConv/SWA Audio Encoder
// ----------------------------------------------------------------------------
struct MatchedStreamingLfmEncoder {
    struct StemStage {
        bool is_dw = false;
        const ggml_tensor* conv_w = nullptr;
        const ggml_tensor* conv_b = nullptr;
        const ggml_tensor* pw_w = nullptr;
        const ggml_tensor* pw_b = nullptr;
        const ggml_tensor* state_in = nullptr;
        const ggml_tensor* state_out = nullptr;
        uint32_t in_t = 0, in_f = 0, in_c = 0;
        uint32_t out_t = 0, out_f = 0, out_c = 0;
    };
    const ggml_tensor* input_raw = nullptr;
    const ggml_tensor* state_in_pos = nullptr;
    const ggml_tensor* state_out_pos = nullptr;
    std::vector<StemStage> stem; // 3 stages (ds0, ds1, ds2)
    const ggml_tensor* pre_enc_out_w = nullptr;
    const ggml_tensor* pre_enc_out_b = nullptr;
    std::vector<MatchedAudioLfmLayer> layers;
    const ggml_tensor* post_ln_w = nullptr;
    float post_ln_eps = 1e-5f;
    const ggml_tensor* mm0_w = nullptr;
    const ggml_tensor* mm0_b = nullptr;
    float mm0_eps = 1e-5f;
    const ggml_tensor* mm1_w = nullptr;
    const ggml_tensor* mm1_b = nullptr;
    const ggml_tensor* mm3_w = nullptr;
    const ggml_tensor* mm3_b = nullptr;
    const ggml_tensor* output_tensor = nullptr;
    const ggml_tensor* positions = nullptr;
    const ggml_tensor* kq_mask = nullptr;
    uint32_t S = 0, H = 0, out_dim = 0, raw_frames = 0, n_mel = 0;
    uint64_t slab_hash = 0;
    AudioLfmSlabDesc slab_desc;
};

bool match_streaming_lfm_encoder(ggml_cgraph* cg, MatchedStreamingLfmEncoder& out) {
    out = MatchedStreamingLfmEncoder{};
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 60) return false;

    const ggml_tensor* last = ggml_graph_node(cg, n_nodes - 1);
    if (!last || last->ne[2] != 1 || last->ne[3] != 1) return false;

    // Projector: LayerNorm(mm0) -> Linear(mm1) -> GELU_ERF -> Linear(mm3)
    const ggml_tensor* mm3_in = nullptr;
    if (!ac_match_linear(last, mm3_in, out.mm3_w, out.mm3_b) || !out.mm3_b) return false;
    const ggml_tensor* gelu_in = nullptr;
    if (!ac_match_unary(mm3_in, GGML_UNARY_OP_GELU_ERF, gelu_in)) return false;
    const ggml_tensor* mm1_in = nullptr;
    if (!ac_match_linear(gelu_in, mm1_in, out.mm1_w, out.mm1_b) || !out.mm1_b) return false;
    const ggml_tensor* ln0_in = nullptr;
    bool ln0_is_ln = false;
    if (!ac_match_norm(mm1_in, ln0_in, out.mm0_w, out.mm0_b, out.mm0_eps, ln0_is_ln) || !ln0_is_ln) return false;
    const ggml_tensor* stack_out = nullptr;
    if (!lfm_match_rmsnorm(ln0_in, stack_out, out.post_ln_w, out.post_ln_eps)) return false;

    out.output_tensor = last;
    out.H = static_cast<uint32_t>(out.post_ln_w->ne[0]);
    out.out_dim = static_cast<uint32_t>(out.mm3_w->ne[1]);
    out.S = static_cast<uint32_t>(last->ne[1]);
    if (out.H < 64u || (out.H % 64u) != 0 || out.S == 0 || (out.out_dim % 16u) != 0) return false;

    // Walk backward through N hybrid ShortConv / SWA layers
    const ggml_tensor* cur = stack_out;
    std::vector<MatchedAudioLfmLayer> rev_layers;
    while (rev_layers.size() < 64u) {
        MatchedAudioLfmLayer ly;
        const ggml_tensor* prev = nullptr;
        if (!match_audio_lfm_layer_backward(cg, n_nodes, cur, ly, prev)) break;
        rev_layers.push_back(ly);
        cur = prev;
    }
    if (rev_layers.empty()) return false;
    out.layers.assign(rev_layers.rbegin(), rev_layers.rend());

    bool has_sc = false, has_attn = false;
    const MatchedAudioLfmLayer* first_attn = nullptr;
    for (const auto& ly : out.layers) {
        if (ly.is_shortconv) {
            has_sc = true;
            if (!ly.state_in_conv || !ly.state_out_conv) return false;
        } else {
            has_attn = true;
            if (!ly.positions || !ly.kq_mask || ly.kv_prefix == 0 ||
                !ly.state_in_k || !ly.state_in_v || !ly.state_out_k || !ly.state_out_v) {
                return false;
            }
            if (!out.positions) out.positions = ly.positions;
            else if (out.positions != ly.positions) return false;
            if (!out.kq_mask) out.kq_mask = ly.kq_mask;
            else if (out.kq_mask != ly.kq_mask) return false;
            if (!first_attn) {
                first_attn = &ly;
            } else if (!lfm_rope_specs_equal(ly.rope, first_attn->rope) ||
                       ly.head_dim != first_attn->head_dim ||
                       ly.kv_prefix != first_attn->kv_prefix) {
                return false;
            }
        }
    }
    if (!has_sc || !has_attn) return false;

    // Match pre_encode_out: ADD(MUL_MAT(pre_enc_out_w, CONT(TRANSPOSE(RESHAPE(ds2_out)))), pre_enc_out_b)
    const ggml_tensor* pre_in = nullptr;
    if (!ac_match_linear(cur, pre_in, out.pre_enc_out_w, out.pre_enc_out_b) || !out.pre_enc_out_b) return false;
    const ggml_tensor* tr = ac_strip_reshape_cont(pre_in);
    if (!tr || tr->op != GGML_OP_TRANSPOSE || !tr->src[0]) return false;
    cur = ac_strip_reshape_cont(tr->src[0]);

    // Match 3 streaming Conv2D/DW2D stem stages backward (ds2 -> ds1 -> ds0)
    auto match_conv_down_stage = [&](const ggml_tensor* node, bool expect_dw_pw,
                                     MatchedStreamingLfmEncoder::StemStage& st,
                                     const ggml_tensor*& out_prev) -> bool {
        st = {};
        const ggml_tensor* silu_in = nullptr;
        if (!ac_match_unary(node, GGML_UNARY_OP_SILU, silu_in)) return false;
        const ggml_tensor* c_cur = ac_strip_reshape_cont(silu_in);
        if (expect_dw_pw) {
            if (!c_cur || c_cur->op != GGML_OP_ADD || !c_cur->src[0] || !c_cur->src[1]) return false;
            st.pw_b = ac_strip_reshape_cont(c_cur->src[1]);
            const ggml_tensor* pw = ac_strip_reshape_cont(c_cur->src[0]);
            if (!ac_is_leaf(st.pw_b) || !pw || pw->op != GGML_OP_CONV_2D || !pw->src[0] || !pw->src[1]) return false;
            if (op_param_i32(pw, 0) != 1 || op_param_i32(pw, 1) != 1 ||
                op_param_i32(pw, 2) != 0 || op_param_i32(pw, 3) != 0 ||
                op_param_i32(pw, 4) != 1 || op_param_i32(pw, 5) != 1) {
                return false;
            }
            st.pw_w = ac_strip_reshape_cont(pw->src[0]);
            if (!ac_is_leaf(st.pw_w) || st.pw_w->ne[0] != 1 || st.pw_w->ne[1] != 1) return false;
            c_cur = ac_strip_reshape_cont(pw->src[1]);
        }
        if (!c_cur || c_cur->op != GGML_OP_ADD || !c_cur->src[0] || !c_cur->src[1]) return false;
        st.conv_b = ac_strip_reshape_cont(c_cur->src[1]);
        const ggml_tensor* conv = ac_strip_reshape_cont(c_cur->src[0]);
        if (!ac_is_leaf(st.conv_b) || !conv) return false;
        const ggml_tensor* pad = nullptr;
        uint32_t conv_out_t = 0, conv_out_f = 0;
        if (expect_dw_pw) {
            if (conv->op != GGML_OP_CONV_2D_DW || !conv->src[0] || !conv->src[1]) return false;
            st.is_dw = true;
            st.conv_w = ac_strip_reshape_cont(conv->src[0]);
            if (op_param_i32(conv, 0) != 2 || op_param_i32(conv, 1) != 2 ||
                op_param_i32(conv, 2) != 0 || op_param_i32(conv, 3) != 1 ||
                op_param_i32(conv, 4) != 1 || op_param_i32(conv, 5) != 1) return false;
            pad = ac_strip_reshape_cont(conv->src[1]);
            conv_out_t = static_cast<uint32_t>(conv->ne[0]);
            conv_out_f = static_cast<uint32_t>(conv->ne[1]);
        } else {
            st.is_dw = false;
            if (conv->op == GGML_OP_CONV_2D && conv->src[0] && conv->src[1]) {
                st.conv_w = ac_strip_reshape_cont(conv->src[0]);
                if (op_param_i32(conv, 0) != 2 || op_param_i32(conv, 1) != 2 ||
                    op_param_i32(conv, 2) != 0 || op_param_i32(conv, 3) != 1 ||
                    op_param_i32(conv, 4) != 1 || op_param_i32(conv, 5) != 1) return false;
                pad = ac_strip_reshape_cont(conv->src[1]);
                conv_out_t = static_cast<uint32_t>(conv->ne[0]);
                conv_out_f = static_cast<uint32_t>(conv->ne[1]);
            } else if (conv->op == GGML_OP_PERMUTE && conv->src[0]) {
                // Standard ggml_conv_2d expands to CONT(PERMUTE(RESHAPE(MUL_MAT(RESHAPE(IM2COL(w, pad)), RESHAPE(w)))))
                const ggml_tensor* mm = ac_strip_reshape_cont(conv->src[0]);
                if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) return false;
                const ggml_tensor* im = ac_strip_reshape_cont(mm->src[0]);
                const ggml_tensor* kw = ac_strip_reshape_cont(mm->src[1]);
                if (!im || im->op != GGML_OP_IM2COL || !im->src[0] || !im->src[1]) return false;
                if (ac_strip_reshape_cont(im->src[0]) != kw) return false;
                if (op_param_i32(im, 0) != 2 || op_param_i32(im, 1) != 2 ||
                    op_param_i32(im, 2) != 0 || op_param_i32(im, 3) != 1 ||
                    op_param_i32(im, 4) != 1 || op_param_i32(im, 5) != 1) return false;
                st.conv_w = kw;
                pad = ac_strip_reshape_cont(im->src[1]);
                conv_out_t = static_cast<uint32_t>(im->ne[1]);
                conv_out_f = static_cast<uint32_t>(im->ne[2]);
            } else {
                return false;
            }
        }
        if (!ac_is_leaf(st.conv_w) || st.conv_w->ne[0] != 3 || st.conv_w->ne[1] != 3) return false;
        if (!pad || pad->op != GGML_OP_PAD || !pad->src[0]) return false;
        // Stem expects strictly right-side zero padding of 1 along dim 0 (lp0=0, rp0=1, others=0).
        if (op_param_i32(pad, 0) != 0 || op_param_i32(pad, 1) != 1 ||
            op_param_i32(pad, 2) != 0 || op_param_i32(pad, 3) != 0 ||
            op_param_i32(pad, 4) != 0 || op_param_i32(pad, 5) != 0 ||
            op_param_i32(pad, 6) != 0 || op_param_i32(pad, 7) != 0) {
            return false;
        }
        const ggml_tensor* cat = ac_strip_reshape_cont(pad->src[0]);
        if (!cat || cat->op != GGML_OP_CONCAT || !cat->src[0] || !cat->src[1]) return false;
        if (op_param_i32(cat, 0) != 0 || cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat)) return false;
        st.state_in = ac_strip_reshape_cont(cat->src[0]);
        if (!ac_is_leaf(st.state_in) || st.state_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(st.state_in)) {
            return false;
        }
        out_prev = ac_strip_reshape_cont(cat->src[1]);
        if (!out_prev || out_prev->ne[0] <= 0 || out_prev->ne[1] <= 0 || out_prev->ne[2] <= 0 ||
            out_prev->ne[3] != 1) {
            return false;
        }
        if (cat->src[0]->ne[0] != 1 || cat->src[0]->ne[1] != out_prev->ne[1] ||
            cat->src[0]->ne[2] != out_prev->ne[2] || cat->src[0]->ne[3] != 1 ||
            cat->ne[0] != out_prev->ne[0] + 1 || cat->ne[1] != out_prev->ne[1] ||
            cat->ne[2] != out_prev->ne[2] || cat->ne[3] != 1) {
            return false;
        }
        if (ggml_nelements(st.state_in) != out_prev->ne[1] * out_prev->ne[2]) return false;
        st.state_out = lfm_find_exact_state_out_view(
            cg, n_nodes, cat,
            1, out_prev->ne[1], out_prev->ne[2], 1,
            cat->nb[0], cat->nb[1], cat->nb[2], cat->nb[3],
            static_cast<size_t>(cat->ne[0] - 1) * cat->nb[0]);
        if (!st.state_out) return false;
        st.in_t = static_cast<uint32_t>(out_prev->ne[0]);
        st.in_f = static_cast<uint32_t>(out_prev->ne[1]);
        st.in_c = static_cast<uint32_t>(out_prev->ne[2]);
        st.out_t = conv_out_t;
        st.out_f = conv_out_f;
        st.out_c = static_cast<uint32_t>(expect_dw_pw ? st.pw_w->ne[3] : st.conv_w->ne[3]);
        return st.out_t > 0 && st.out_f > 0 && (st.out_c % 16u) == 0;
    };

    MatchedStreamingLfmEncoder::StemStage s2, s1, s0;
    const ggml_tensor *p2 = nullptr, *p1 = nullptr, *p0 = nullptr;
    if (!match_conv_down_stage(cur, true, s2, p2)) return false;
    if (!match_conv_down_stage(p2, true, s1, p1)) return false;
    if (!match_conv_down_stage(p1, false, s0, p0)) return false;
    if (!ac_is_leaf(p0) || s0.in_c != 1u || s2.out_t != out.S) return false;

    out.input_raw = p0;
    out.raw_frames = s0.in_t;
    out.n_mel = s0.in_f;
    out.stem = {s0, s1, s2};
    lfm_find_pos_state(cg, n_nodes, out.S, out.state_in_pos, out.state_out_pos);

    // Verify 100% of cgraph nodes and explicit OUTPUT tensors are covered.
    std::vector<const ggml_tensor*> cov_outs = {
        out.output_tensor, s0.state_out, s1.state_out, s2.state_out
    };
    if (out.state_out_pos) cov_outs.push_back(out.state_out_pos);
    std::vector<const ggml_tensor*> exp_leaves = {
        out.input_raw, out.positions, out.kq_mask, out.state_in_pos,
        out.pre_enc_out_w, out.pre_enc_out_b, out.post_ln_w,
        out.mm0_w, out.mm0_b, out.mm1_w, out.mm1_b, out.mm3_w, out.mm3_b,
        s0.conv_w, s0.conv_b, s0.state_in,
        s1.conv_w, s1.conv_b, s1.pw_w, s1.pw_b, s1.state_in,
        s2.conv_w, s2.conv_b, s2.pw_w, s2.pw_b, s2.state_in,
    };
    for (const auto& ly : out.layers) {
        exp_leaves.push_back(ly.ln1_w);
        exp_leaves.push_back(ly.attn_post_w);
        exp_leaves.push_back(ly.ln2_w);
        exp_leaves.push_back(ly.ffn_gate_w);
        exp_leaves.push_back(ly.ffn_up_w);
        exp_leaves.push_back(ly.ffn_down_w);
        exp_leaves.push_back(ly.ffn_post_w);
        if (ly.is_shortconv) {
            cov_outs.push_back(ly.state_out_conv);
            exp_leaves.push_back(ly.conv_pw1_w);
            exp_leaves.push_back(ly.conv_dw_w);
            exp_leaves.push_back(ly.conv_pw2_w);
            exp_leaves.push_back(ly.state_in_conv);
        } else {
            cov_outs.push_back(ly.state_out_k);
            cov_outs.push_back(ly.state_out_v);
            exp_leaves.push_back(ly.q_w);
            exp_leaves.push_back(ly.k_w);
            exp_leaves.push_back(ly.v_w);
            exp_leaves.push_back(ly.o_w);
            exp_leaves.push_back(ly.q_norm_w);
            exp_leaves.push_back(ly.k_norm_w);
            exp_leaves.push_back(ly.attn_gate_w);
            exp_leaves.push_back(ly.state_in_k);
            exp_leaves.push_back(ly.state_in_v);
        }
    }
    if (!lfm_verify_full_graph_coverage(cg, cov_outs, exp_leaves)) return false;

    // Build complete slab descriptor covering every weight tensor, layout, buffer generation & scalar param.
    AudioLfmSlabDesc desc;
    desc.kind = 1u;
    desc.params = {
        out.layers.size(), out.H, out.out_dim, out.n_mel,
        lfm_f32_bits(out.post_ln_eps), lfm_f32_bits(out.mm0_eps),
    };
    bool ok = true;
    for (const auto& st : out.stem) {
        desc.params.push_back(st.is_dw ? 1ULL : 0ULL);
        desc.params.push_back(st.in_f);
        desc.params.push_back(st.in_c);
        desc.params.push_back(st.out_f);
        desc.params.push_back(st.out_c);
        ok = ok && lfm_add_tensor_key(desc, st.conv_w);
        ok = ok && lfm_add_tensor_key(desc, st.conv_b);
        ok = ok && lfm_add_tensor_key(desc, st.pw_w, true);
        ok = ok && lfm_add_tensor_key(desc, st.pw_b, true);
    }
    ok = ok && lfm_add_tensor_key(desc, out.pre_enc_out_w);
    ok = ok && lfm_add_tensor_key(desc, out.pre_enc_out_b);
    ok = ok && lfm_add_tensor_key(desc, out.post_ln_w);
    ok = ok && lfm_add_tensor_key(desc, out.mm0_w);
    ok = ok && lfm_add_tensor_key(desc, out.mm0_b);
    ok = ok && lfm_add_tensor_key(desc, out.mm1_w);
    ok = ok && lfm_add_tensor_key(desc, out.mm1_b);
    ok = ok && lfm_add_tensor_key(desc, out.mm3_w);
    ok = ok && lfm_add_tensor_key(desc, out.mm3_b);
    for (const auto& ly : out.layers) {
        lfm_append_layer_desc(desc, ly, ok);
    }
    if (!ok) return false;
    out.slab_hash = lfm_hash_slab_desc(desc);
    out.slab_desc = std::move(desc);
    return true;
}

bool try_execute_audio_streaming_lfm_encoder(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    MatchedStreamingLfmEncoder g;
    if (!match_streaming_lfm_encoder(cgraph, g)) return false;

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;
    const uint32_t nc = rt->num_cores();
    if ((g.H % (nc * 16u)) != 0 || (g.out_dim % 16u) != 0) return false;
    for (const auto& ly : g.layers) {
        if ((ly.ffn_size % (nc * 16u)) != 0) return false;
    }

    ggml_backend_buffer_t w_ggml_buf = g.post_ln_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return false;

    auto& cs = get_conformer_state(ctx);
    std::lock_guard<std::mutex> cache_lk(cs.audio_lfm_mu);
    const uint64_t slab_key = g.slab_hash;
    const bool mmap = ctx.opt_mmap_ion;

    // 1. Build/reuse persistent model slab (weights + stem conv weights + norms/biases + time-major conv_dw)
    auto sit = cs.audio_lfm_slabs.find(slab_key);
    if (sit != cs.audio_lfm_slabs.end() && !(sit->second.desc == g.slab_desc)) {
        lfm_evict_slab_locked(cs, slab_key);
        sit = cs.audio_lfm_slabs.end();
    }
    if (sit == cs.audio_lfm_slabs.end()) {
        AudioLfmModelSlab slab;
        slab.desc = g.slab_desc;
        slab.slab_id = cs.next_audio_lfm_slab_id++;
        slab.H = g.H;
        slab.out_dim = g.out_dim;
        slab.out_dim_pad = align_up_u32(g.out_dim, 64u);

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 7u + 4u);
        wreqs.push_back({g.pre_enc_out_w, 0u});
        for (const auto& ly : g.layers) {
            if (ly.is_shortconv) {
                wreqs.push_back({ly.conv_pw1_w, 0u});
                wreqs.push_back({ly.conv_pw2_w, 0u});
            } else {
                wreqs.push_back({ly.q_w, 0u});
                wreqs.push_back({ly.k_w, 0u});
                wreqs.push_back({ly.v_w, 0u});
                wreqs.push_back({ly.o_w, 0u});
            }
            wreqs.push_back({ly.ffn_gate_w, 0u});
            wreqs.push_back({ly.ffn_up_w, 0u});
            wreqs.push_back({ly.ffn_down_w, 0u});
        }
        wreqs.push_back({g.mm1_w, 0u});
        wreqs.push_back({g.mm3_w, 0u});
        for (const auto& wr : wreqs) {
            if (!wr.first || wr.first->buffer != w_ggml_buf) return false;
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, slab_key, slab.wslab)) return false;

        std::vector<uint8_t> aux_buf;
        uint64_t aux_cur = 0;
        auto stage_raw = [&](const void* data, size_t nbytes) -> uint64_t {
            aux_cur = align_up_sz(static_cast<size_t>(aux_cur), 256u);
            const uint64_t off = aux_cur;
            aux_buf.resize(static_cast<size_t>(off + nbytes), 0u);
            if (data && nbytes > 0) std::memcpy(aux_buf.data() + off, data, nbytes);
            aux_cur += nbytes;
            return off;
        };
        auto stage_f32 = [&](const ggml_tensor* t, uint32_t pad_to = 0u) -> uint64_t {
            if (!t) return 0ULL;
            auto v = fetch_tensor_as_f32_flat(t);
            if (pad_to > v.size()) v.resize(pad_to, 0.0f);
            return stage_raw(v.data(), v.size() * sizeof(float));
        };

        // Pack 3 stem conv stages with (H_npu=time, W_npu=freq) transposed 3x3 kernels
        slab.stem_offs.resize(g.stem.size());
        for (size_t i = 0; i < g.stem.size(); ++i) {
            const auto& st = g.stem[i];
            auto& so = slab.stem_offs[i];
            so.is_dw = st.is_dw;
            so.in_ch = st.in_c;
            so.out_ch = st.out_c;
            auto w_f32 = fetch_tensor_as_f32_flat(st.conv_w);
            // Transpose 3x3 kernel (f_k, t_k) -> (t_k, f_k) because NPU H=time, W=freq
            std::vector<float> w_t(w_f32.size());
            const size_t n_planes = w_f32.size() / 9u;
            for (size_t p = 0; p < n_planes; ++p) {
                for (size_t fk = 0; fk < 3u; ++fk) {
                    for (size_t tk = 0; tk < 3u; ++tk) {
                        w_t[p * 9u + tk * 3u + fk] = w_f32[p * 9u + fk * 3u + tk];
                    }
                }
            }
            if (st.is_dw) {
                auto pk = pack_conv2d_dw_weight_to_f32(w_t.data(), 3u, 3u, st.in_c);
                so.w_off = stage_raw(pk.data(), pk.size() * sizeof(float));
                so.b_off = stage_f32(st.conv_b, st.in_c);
                // 1x1 pointwise conv
                Conv2dConfig pc;
                pc.N = 1u; pc.IH = st.out_t; pc.IW = st.out_f;
                pc.IC = st.in_c; pc.OC = st.out_c; pc.KH = 1u; pc.KW = 1u;
                pc.stride_h = 1u; pc.stride_w = 1u;
                pc.pad_top = 0u; pc.pad_bottom = 0u; pc.pad_left = 0u; pc.pad_right = 0u;
                pc.input_is_nchw = false; pc.output_is_nchw = (i + 1u == g.stem.size());
                pc.has_bias = true; pc.post_act = DiffusionActKind::Silu;
                const auto psp = plan_conv2d_scratch(pc);
                so.pw_k_pad = psp.k_pad;
                so.pw_oc_pad = psp.oc_pad;
                auto pw_f32 = fetch_tensor_as_f32_flat(st.pw_w);
                std::vector<uint16_t> pw_pk;
                repack_conv2d_weight_f32_to_bf16(pw_f32.data(), 1u, 1u, st.in_c, st.out_c,
                                                 psp.k_pad, psp.oc_pad, pw_pk);
                so.pw_w_off = stage_raw(pw_pk.data(), pw_pk.size() * sizeof(uint16_t));
                so.pw_b_off = stage_f32(st.pw_b, psp.oc_pad);
            } else {
                Conv2dConfig cc;
                cc.N = 1u; cc.IH = st.in_t + 2u; cc.IW = st.in_f;
                cc.IC = st.in_c; cc.OC = st.out_c; cc.KH = 3u; cc.KW = 3u;
                cc.stride_h = 2u; cc.stride_w = 2u;
                cc.pad_top = 0u; cc.pad_bottom = 0u; cc.pad_left = 1u; cc.pad_right = 1u;
                cc.input_is_nchw = false; cc.output_is_nchw = false;
                cc.has_bias = true; cc.post_act = DiffusionActKind::Silu;
                const auto csp = plan_conv2d_scratch(cc);
                so.k_pad = csp.k_pad;
                so.oc_pad = csp.oc_pad;
                std::vector<uint16_t> pk;
                repack_conv2d_weight_f32_to_bf16(w_t.data(), 3u, 3u, st.in_c, st.out_c,
                                                 csp.k_pad, csp.oc_pad, pk);
                so.w_off = stage_raw(pk.data(), pk.size() * sizeof(uint16_t));
                so.b_off = stage_f32(st.conv_b, csp.oc_pad);
            }
        }

        slab.off_pre_enc_b = stage_f32(g.pre_enc_out_b);
        slab.off_post_ln_w = stage_f32(g.post_ln_w);
        slab.off_mm0_w = stage_f32(g.mm0_w);
        slab.off_mm0_b = stage_f32(g.mm0_b);
        slab.off_mm1_b = stage_f32(g.mm1_b);
        slab.off_mm3_b = stage_f32(g.mm3_b);

        slab.layer_offs.resize(g.layers.size());
        bool rope_built = false;
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto& lo = slab.layer_offs[il];
            lo.ln1_w = stage_f32(ly.ln1_w);
            lo.ln2_w = stage_f32(ly.ln2_w);
            if (ly.is_shortconv) {
                auto dw_raw = fetch_tensor_as_f32_flat(ly.conv_dw_w);
                auto dw_tm = pack_dw_conv1d_weight_kc_to_time_major(dw_raw.data(), ly.conv_kernel, g.H);
                lo.conv_dw_w = stage_raw(dw_tm.data(), dw_tm.size() * sizeof(float));
            } else {
                lo.q_nw = stage_f32(ly.q_norm_w);
                lo.k_nw = stage_f32(ly.k_norm_w);
                if (!rope_built) {
                    build_rope_freq_table(ly.rope, nullptr, ly.head_dim, slab.rope_table);
                    slab.kv_prefix = ly.kv_prefix;
                    rope_built = true;
                }
            }
        }

        aux_buf.resize(align_up_sz(std::max<size_t>(aux_buf.size(), 4096u), 4096u), 0u);
        slab.aux_ion = rt->alloc_ion(aux_buf.size());
        slab.aux_ion.upload(aux_buf.data(), aux_buf.size(), 0);
        slab.ion_bytes = lfm_slab_ion_bytes(slab);
        sit = cs.audio_lfm_slabs.emplace(slab_key, std::move(slab)).first;
        cs.audio_lfm_slab_lru.push_back(slab_key);
        lfm_enforce_cache_budget_locked(cs, slab_key);
    }
    const auto& slab = sit->second;

    // 2. Build/reuse compiled program for (slab_key, slab_id, raw_frames, S, num_cores, core_start)
    uint64_t pkey = mix_hash(slab_key, 0xE4C01F3AULL);
    pkey = mix_hash(pkey, slab.slab_id);
    pkey = mix_hash(pkey, (static_cast<uint64_t>(g.raw_frames) << 32) | g.S);
    pkey = mix_hash(pkey, (static_cast<uint64_t>(nc) << 8) | rt->core_start());

    auto pit = cs.audio_lfm_progs.find(pkey);
    if (pit == cs.audio_lfm_progs.end()) {
        if (cs.audio_lfm_progs.size() >= ConformerBackendState::kMaxAudioLfmProgs &&
            !cs.audio_lfm_prog_lru.empty()) {
            cs.audio_lfm_progs.erase(cs.audio_lfm_prog_lru.front());
            cs.audio_lfm_prog_lru.pop_front();
        }
        AudioLfmProg prog;
        prog.owner_slab_key = slab_key;
        prog.owner_slab_id = slab.slab_id;
        prog.S = g.S;
        prog.raw_frames = g.raw_frames;
        prog.ds1_t = g.stem[1].in_t;
        prog.ds2_t = g.stem[2].in_t;
        prog.num_cores = nc;
        prog.core_start = rt->core_start();

        uint32_t max_ffn = 0, max_kv_dim = 0, max_q_dim = 0, max_d = 0, kv_prefix = slab.kv_prefix;
        for (const auto& ly : g.layers) {
            max_ffn = std::max(max_ffn, ly.ffn_size);
            if (!ly.is_shortconv) {
                max_q_dim = std::max(max_q_dim, ly.n_heads * ly.head_dim);
                max_kv_dim = std::max(max_kv_dim, ly.n_kv_heads * ly.head_dim);
                max_d = std::max(max_d, ly.head_dim);
            }
        }
        uint32_t kv_bucket = 0, b_kv = 0;
        plan_bidir_attention_scratch(kv_prefix + g.S, max_d, kv_bucket, b_kv);
        prog.kv_bucket = kv_bucket;

        // Plan stem Conv2D/DW2D scratch
        Conv2dConfig c0;
        c0.N = 1u; c0.IH = g.stem[0].in_t + 2u; c0.IW = g.stem[0].in_f;
        c0.IC = g.stem[0].in_c; c0.OC = g.stem[0].out_c; c0.KH = 3u; c0.KW = 3u;
        c0.stride_h = 2u; c0.stride_w = 2u;
        c0.pad_top = 0u; c0.pad_bottom = 0u; c0.pad_left = 1u; c0.pad_right = 1u;
        c0.input_is_nchw = false; c0.output_is_nchw = false;
        c0.has_bias = true; c0.post_act = DiffusionActKind::Silu;
        const auto sp0 = plan_conv2d_scratch(c0);

        Conv2dDwConfig dw1;
        dw1.IH = g.stem[1].in_t + 2u; dw1.IW = g.stem[1].in_f; dw1.C = g.stem[1].in_c;
        dw1.KH = 3u; dw1.KW = 3u; dw1.stride_h = 2u; dw1.stride_w = 2u; dw1.pad_h = 0u; dw1.pad_w = 1u;
        dw1.has_bias = true; dw1.post_act = AudioConvAct::None;
        const auto sp_dw1 = plan_conv2d_dw_scratch(dw1);

        Conv2dConfig pw1;
        pw1.N = 1u; pw1.IH = g.stem[1].out_t; pw1.IW = g.stem[1].out_f;
        pw1.IC = g.stem[1].in_c; pw1.OC = g.stem[1].out_c; pw1.KH = 1u; pw1.KW = 1u;
        pw1.stride_h = 1u; pw1.stride_w = 1u;
        pw1.pad_top = 0u; pw1.pad_bottom = 0u; pw1.pad_left = 0u; pw1.pad_right = 0u;
        pw1.input_is_nchw = false; pw1.output_is_nchw = false;
        pw1.has_bias = true; pw1.post_act = DiffusionActKind::Silu;
        const auto sp_pw1 = plan_conv2d_scratch(pw1);

        Conv2dDwConfig dw2;
        dw2.IH = g.stem[2].in_t + 2u; dw2.IW = g.stem[2].in_f; dw2.C = g.stem[2].in_c;
        dw2.KH = 3u; dw2.KW = 3u; dw2.stride_h = 2u; dw2.stride_w = 2u; dw2.pad_h = 0u; dw2.pad_w = 1u;
        dw2.has_bias = true; dw2.post_act = AudioConvAct::None;
        const auto sp_dw2 = plan_conv2d_dw_scratch(dw2);

        Conv2dConfig pw2;
        pw2.N = 1u; pw2.IH = g.stem[2].out_t; pw2.IW = g.stem[2].out_f;
        pw2.IC = g.stem[2].in_c; pw2.OC = g.stem[2].out_c; pw2.KH = 1u; pw2.KW = 1u;
        pw2.stride_h = 1u; pw2.stride_w = 1u;
        pw2.pad_top = 0u; pw2.pad_bottom = 0u; pw2.pad_left = 0u; pw2.pad_right = 0u;
        pw2.input_is_nchw = false; pw2.output_is_nchw = true;
        pw2.has_bias = true; pw2.post_act = DiffusionActKind::Silu;
        const auto sp_pw2 = plan_conv2d_scratch(pw2);

        uint64_t acur = 0;
        auto alloc_a = [&](uint64_t b) {
            const uint64_t o = acur;
            acur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(b, 4096ULL)), 4096u);
            return o;
        };
        const uint64_t off_ds0_in = alloc_a(static_cast<uint64_t>(c0.IH) * c0.IW * 2ULL);
        const uint64_t off_ds1_in = alloc_a(static_cast<uint64_t>(dw1.IH) * dw1.IW * dw1.C * 2ULL);
        const uint64_t off_ds2_in = alloc_a(static_cast<uint64_t>(dw2.IH) * dw2.IW * dw2.C * 2ULL);
        const uint64_t off_dw_mid = alloc_a(std::max(static_cast<uint64_t>(sp_dw1.OH) * sp_dw1.OW * dw1.C,
                                                     static_cast<uint64_t>(sp_dw2.OH) * sp_dw2.OW * dw2.C) * 2ULL);
        const uint64_t off_stem_nchw = alloc_a(static_cast<uint64_t>(g.S) * g.stem[2].out_f * g.stem[2].out_c * 2ULL);
        const uint64_t off_stem_flat = alloc_a(static_cast<uint64_t>(g.S) * g.stem[2].out_f * g.stem[2].out_c * 2ULL);
        const uint64_t off_im2col = alloc_a(std::max({sp0.im2col_bytes, sp_pw1.im2col_bytes, sp_pw2.im2col_bytes}));
        const uint64_t off_nhwc_out = alloc_a(std::max({sp0.nhwc_out_bytes, sp_pw1.nhwc_out_bytes, sp_pw2.nhwc_out_bytes}));
        const uint64_t off_dw_scr = alloc_a(std::max(sp_dw1.scratch_bytes, sp_dw2.scratch_bytes));

        const uint64_t off_hidden = alloc_a(static_cast<uint64_t>(g.S) * g.H * 2ULL);
        const uint64_t off_norm = alloc_a(static_cast<uint64_t>(g.S) * g.H * 2ULL);
        const uint64_t off_bcx = alloc_a(static_cast<uint64_t>(g.S) * 3u * g.H * 2ULL);
        const uint64_t off_q = alloc_a(static_cast<uint64_t>(g.S) * max_q_dim * 2ULL);
        const uint64_t off_k = alloc_a(static_cast<uint64_t>(g.S) * max_kv_dim * 2ULL);
        const uint64_t off_v = alloc_a(static_cast<uint64_t>(g.S) * max_kv_dim * 2ULL);
        const uint64_t off_k_scr = alloc_a(static_cast<uint64_t>(kv_bucket) * max_kv_dim * 2ULL);
        const uint64_t off_v_scr = alloc_a(static_cast<uint64_t>(kv_bucket) * max_kv_dim * 2ULL);
        const uint64_t off_attn_out = alloc_a(static_cast<uint64_t>(g.S) * std::max(max_q_dim, g.H) * 2ULL);
        const uint64_t off_proj_tmp = alloc_a(static_cast<uint64_t>(g.S) * g.H * 2ULL);
        const uint64_t off_ffn_gate = alloc_a(static_cast<uint64_t>(g.S) * max_ffn * 2ULL);
        const uint64_t off_ffn_up = alloc_a(static_cast<uint64_t>(g.S) * max_ffn * 2ULL);
        const uint32_t mm1_dim = static_cast<uint32_t>(g.mm1_w->ne[1]);
        const uint64_t off_mm1_out = alloc_a(static_cast<uint64_t>(g.S) * mm1_dim * 2ULL);
        const uint64_t off_out = alloc_a(static_cast<uint64_t>(g.S) * g.out_dim * 2ULL);

        prog.off_ds0_in = off_ds0_in;
        prog.off_ds1_in = off_ds1_in;
        prog.off_ds2_in = off_ds2_in;
        prog.off_out = off_out;
        prog.act_ion = rt->alloc_ion(static_cast<size_t>(acur));
        if (mmap) prog.act_ion.map();

        // State ION (conv states FP32 + KV prefix states BF16)
        uint64_t scur = 0;
        auto alloc_s = [&](uint64_t b) {
            const uint64_t o = scur;
            scur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(b, 256ULL)), 256u);
            return o;
        };
        prog.conv_state_offs.assign(g.layers.size(), 0ULL);
        prog.k_state_offs.assign(g.layers.size(), 0ULL);
        prog.v_state_offs.assign(g.layers.size(), 0ULL);
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            if (ly.is_shortconv) {
                prog.conv_state_offs[il] = alloc_s(static_cast<uint64_t>(ly.conv_kernel - 1u) * g.H * sizeof(float));
            } else {
                const uint64_t kv_b = static_cast<uint64_t>(ly.kv_prefix) * ly.n_kv_heads * ly.head_dim * 2ULL;
                prog.k_state_offs[il] = alloc_s(kv_b);
                prog.v_state_offs[il] = alloc_s(kv_b);
            }
        }
        prog.state_ion = rt->alloc_ion(static_cast<size_t>(align_up_sz(std::max<uint64_t>(scur, 4096ULL), 4096u)));
        if (mmap) prog.state_ion.map();

        // Dyn ION (RoPE cos/sin + 2D F32 mask)
        uint64_t dcur = 0;
        prog.off_rope_cos = dcur;
        dcur += align_up_sz(static_cast<size_t>(g.S) * (max_d / 2u) * sizeof(float), 4096u);
        prog.off_rope_sin = dcur;
        dcur += align_up_sz(static_cast<size_t>(g.S) * (max_d / 2u) * sizeof(float), 4096u);
        prog.off_mask = dcur;
        dcur += align_up_sz(static_cast<size_t>(g.S) * kv_bucket * sizeof(float), 4096u);
        prog.dyn_ion = rt->alloc_ion(static_cast<size_t>(std::max<uint64_t>(dcur, 4096ULL)));
        if (mmap) prog.dyn_ion.map();

        constexpr uint8_t kTagAct = 4u;
        constexpr uint8_t kTagDyn = 10u;
        constexpr uint8_t kTagAux = 19u;
        constexpr uint8_t kTagState = 14u;
        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x28u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());

        // Stem ds0 -> writes directly into ds1_in[1..ds1_t]
        c0.tag_in = kTagAct; c0.offset_in = off_ds0_in;
        c0.tag_out = kTagAct; c0.offset_out = off_ds1_in + static_cast<uint64_t>(dw1.IW) * dw1.C * 2ULL;
        c0.tag_scratch = kTagAct; c0.offset_im2col = off_im2col; c0.offset_nhwc_out = off_nhwc_out;
        c0.tag_weight = kTagAux; c0.offset_weight = slab.stem_offs[0].w_off;
        c0.tag_bias = kTagAux; c0.offset_bias = slab.stem_offs[0].b_off;
        c0.emit_end_barrier = true; c0.barrier_msg_id = take_msg();
        emit_conv2d_4core(cmd, c0);

        // Stem ds1: DW2D -> 1x1 PW Conv2D (SiLU) -> writes directly into ds2_in[1..ds2_t]
        dw1.tag_in = kTagAct; dw1.offset_in = off_ds1_in;
        dw1.tag_out = kTagAct; dw1.offset_out = off_dw_mid;
        dw1.tag_scratch = kTagAct; dw1.offset_scratch = off_dw_scr;
        dw1.tag_weight = kTagAux; dw1.offset_weight = slab.stem_offs[1].w_off;
        dw1.tag_bias = kTagAux; dw1.offset_bias = slab.stem_offs[1].b_off;
        dw1.emit_end_barrier = true; dw1.barrier_msg_id = take_msg();
        emit_conv2d_dw_4core(cmd, dw1);

        pw1.tag_in = kTagAct; pw1.offset_in = off_dw_mid;
        pw1.tag_out = kTagAct; pw1.offset_out = off_ds2_in + static_cast<uint64_t>(dw2.IW) * dw2.C * 2ULL;
        pw1.tag_scratch = kTagAct; pw1.offset_im2col = off_im2col; pw1.offset_nhwc_out = off_nhwc_out;
        pw1.tag_weight = kTagAux; pw1.offset_weight = slab.stem_offs[1].pw_w_off;
        pw1.tag_bias = kTagAux; pw1.offset_bias = slab.stem_offs[1].pw_b_off;
        pw1.emit_end_barrier = true; pw1.barrier_msg_id = take_msg();
        emit_conv2d_4core(cmd, pw1);

        // Stem ds2: DW2D -> 1x1 PW Conv2D (SiLU, NCHW [C, S, F]) -> Permute [C, S, F] -> [S, C*F]
        dw2.tag_in = kTagAct; dw2.offset_in = off_ds2_in;
        dw2.tag_out = kTagAct; dw2.offset_out = off_dw_mid;
        dw2.tag_scratch = kTagAct; dw2.offset_scratch = off_dw_scr;
        dw2.tag_weight = kTagAux; dw2.offset_weight = slab.stem_offs[2].w_off;
        dw2.tag_bias = kTagAux; dw2.offset_bias = slab.stem_offs[2].b_off;
        dw2.emit_end_barrier = true; dw2.barrier_msg_id = take_msg();
        emit_conv2d_dw_4core(cmd, dw2);

        pw2.tag_in = kTagAct; pw2.offset_in = off_dw_mid;
        pw2.tag_out = kTagAct; pw2.offset_out = off_stem_nchw;
        pw2.tag_scratch = kTagAct; pw2.offset_im2col = off_im2col; pw2.offset_nhwc_out = off_nhwc_out;
        pw2.tag_weight = kTagAux; pw2.offset_weight = slab.stem_offs[2].pw_w_off;
        pw2.tag_bias = kTagAux; pw2.offset_bias = slab.stem_offs[2].pw_b_off;
        pw2.emit_end_barrier = true; pw2.barrier_msg_id = take_msg();
        emit_conv2d_4core(cmd, pw2);

        {
            PermuteChwToHcwConfig pc;
            pc.C = g.stem[2].out_c; pc.H = g.S; pc.W = g.stem[2].out_f;
            pc.tag_in = kTagAct; pc.offset_in = off_stem_nchw;
            pc.tag_out = kTagAct; pc.offset_out = off_stem_flat;
            pc.emit_end_barrier = true; pc.barrier_msg_id = take_msg();
            emit_permute_chw_to_hcw_4core(cmd, pc);
        }

        // pre_encode.out linear
        lfm_emit_linear(cmd, g.S, off_stem_flat, off_hidden,
                        find_whisper_mat(slab.wslab, wbuf, g.pre_enc_out_w),
                        kTagAct, kTagAux, slab.off_pre_enc_b, true, take_msg);

        // 17L Hybrid ShortConv + SWA stack
        lfm_emit_layers(*rt, mmap, cmd, prog.progs, g.layers, slab, wbuf,
                        g.S, g.H, kv_bucket,
                        kTagAct, kTagAux, kTagState, kTagDyn,
                        off_hidden, off_norm, off_bcx,
                        off_q, off_k, off_v, 0ULL, off_k_scr, off_v_scr,
                        off_attn_out, off_proj_tmp, off_ffn_gate, off_ffn_up,
                        prog.off_rope_cos, prog.off_rope_sin, prog.off_mask,
                        prog.conv_state_offs, prog.k_state_offs, prog.v_state_offs,
                        take_msg);

        // Post RMSNorm -> Projector LayerNorm -> Linear(GELU_ERF) -> Linear
        {
            RmsNormConfig rn;
            rn.M = g.S; rn.hidden = g.H; rn.eps = g.post_ln_eps; rn.has_weight = true;
            rn.tag_input = kTagAct; rn.offset_input = off_hidden;
            rn.tag_weight = kTagAux; rn.offset_weight = slab.off_post_ln_w;
            rn.tag_output = kTagAct; rn.offset_output = off_norm;
            rn.emit_end_barrier = true; rn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, rn);

            LayerNormConfig ln;
            ln.M = g.S; ln.hidden = g.H; ln.eps = g.mm0_eps;
            ln.has_bias = true;
            ln.tag_input = kTagAct; ln.offset_input = off_norm;
            ln.tag_weight = kTagAux; ln.offset_weight = slab.off_mm0_w;
            ln.tag_bias = kTagAux; ln.offset_bias = slab.off_mm0_b;
            ln.tag_output = kTagAct; ln.offset_output = off_hidden;
            ln.emit_end_barrier = true; ln.barrier_msg_id = take_msg();
            emit_layernorm_4core(cmd, ln);
        }
        lfm_emit_linear(cmd, g.S, off_hidden, off_mm1_out,
                        find_whisper_mat(slab.wslab, wbuf, g.mm1_w),
                        kTagAct, kTagAux, slab.off_mm1_b, true, take_msg, MatMulPostAct::GeluErf);
        lfm_emit_linear(cmd, g.S, off_mm1_out, off_out,
                        find_whisper_mat(slab.wslab, wbuf, g.mm3_w),
                        kTagAct, kTagAux, slab.off_mm3_b, true, take_msg);

        cmd.finalize();
        prog.progs.push_back(detail::StaticProgram::upload(*rt, cmd, mmap));
        prog.ion_bytes = lfm_prog_ion_bytes(prog);
        pit = cs.audio_lfm_progs.emplace(pkey, std::move(prog)).first;
        cs.audio_lfm_prog_lru.push_back(pkey);
        lfm_enforce_cache_budget_locked(cs, slab_key);
    }
    auto& prog = pit->second;

    // 3. Stage dynamic inputs (raw mel + ds0/ds1/ds2 left states + trailing zero rows + conv/kv states + rope/mask)
    {
        auto raw_f32 = fetch_tensor_as_f32_flat(g.input_raw); // [n_mel, raw_frames]
        auto ds0_in = fetch_tensor_as_f32_flat(g.stem[0].state_in); // [n_mel]
        const uint32_t T0 = g.raw_frames, F0 = g.n_mel;
        std::vector<uint16_t> ds0_bf16(static_cast<size_t>(T0 + 2u) * F0, 0u);
        f32_to_bf16_vec(ds0_in.data(), ds0_bf16.data(), F0);
        for (uint32_t t = 0; t < T0; ++t) {
            uint16_t* dst = ds0_bf16.data() + static_cast<size_t>(t + 1u) * F0;
            for (uint32_t f = 0; f < F0; ++f) {
                dst[f] = f32_to_bf16(raw_f32[static_cast<size_t>(f) * T0 + t]);
            }
        }
        upload_bf16_slice(prog.act_ion, prog.off_ds0_in, ds0_bf16.data(), ds0_bf16.size(), mmap);

        // ds0 state_out = last frame (raw_f32[:, T0-1] if T0>0 else ds0_in)
        std::vector<float> ds0_out(F0, 0.0f);
        if (T0 > 0u) {
            for (uint32_t f = 0; f < F0; ++f) ds0_out[f] = raw_f32[static_cast<size_t>(f) * T0 + (T0 - 1u)];
        } else {
            ds0_out = ds0_in;
        }
        store_f32_to_tensor(g.stem[0].state_out, ds0_out);

        // ds1 and ds2 left states [C, F] -> [F, C] at row 0, plus trailing zero row at T+1
        auto stage_ds_left = [&](const MatchedStreamingLfmEncoder::StemStage& st, uint64_t base_off) {
            auto s_in = fetch_tensor_as_f32_flat(st.state_in); // [in_c, in_f]
            const size_t row_elems = static_cast<size_t>(st.in_f) * st.in_c;
            std::vector<uint16_t> left_bf(row_elems, 0u);
            for (uint32_t c = 0; c < st.in_c; ++c) {
                for (uint32_t f = 0; f < st.in_f; ++f) {
                    left_bf[static_cast<size_t>(f) * st.in_c + c] =
                        f32_to_bf16(s_in[static_cast<size_t>(c) * st.in_f + f]);
                }
            }
            upload_bf16_slice(prog.act_ion, base_off, left_bf.data(), row_elems, mmap);
            std::vector<uint16_t> zero_row(row_elems, 0u);
            upload_bf16_slice(prog.act_ion, base_off + static_cast<uint64_t>(st.in_t + 1u) * row_elems * 2ULL,
                              zero_row.data(), row_elems, mmap);
        };
        stage_ds_left(g.stem[1], prog.off_ds1_in);
        stage_ds_left(g.stem[2], prog.off_ds2_in);
    }

    // Upload layer states (conv_state [H, d_conv] -> [d_conv, H] F32; K/V [prefix, kv_dim] BF16)
    for (size_t il = 0; il < g.layers.size(); ++il) {
        const auto& ly = g.layers[il];
        if (ly.is_shortconv) {
            const uint32_t d_conv = ly.conv_kernel - 1u;
            auto st_f32 = fetch_tensor_as_f32_flat(ly.state_in_conv); // [H, d_conv]
            std::vector<float> tm(static_cast<size_t>(d_conv) * g.H, 0.0f);
            for (uint32_t ch = 0; ch < g.H; ++ch) {
                for (uint32_t k = 0; k < d_conv; ++k) {
                    tm[static_cast<size_t>(k) * g.H + ch] = st_f32[static_cast<size_t>(ch) * d_conv + k];
                }
            }
            const size_t bytes = tm.size() * sizeof(float);
            uint8_t* m = mmap ? static_cast<uint8_t*>(prog.state_ion.map()) : nullptr;
            if (m) {
                std::memcpy(m + prog.conv_state_offs[il], tm.data(), bytes);
                prog.state_ion.flush(static_cast<size_t>(prog.conv_state_offs[il]), bytes);
            } else {
                prog.state_ion.upload(tm.data(), bytes, static_cast<size_t>(prog.conv_state_offs[il]));
            }
        } else {
            auto k_in = fetch_tensor_as_f32_flat(ly.state_in_k);
            auto v_in = fetch_tensor_as_f32_flat(ly.state_in_v);
            upload_f32_as_bf16_slice(prog.state_ion, prog.k_state_offs[il], k_in.data(), k_in.size(), mmap);
            upload_f32_as_bf16_slice(prog.state_ion, prog.v_state_offs[il], v_in.data(), v_in.size(), mmap);
        }
    }

    // Upload RoPE cos/sin & 2D F32 attention mask
    {
        auto pos_i64 = fetch_tensor_i64_flat(g.positions);
        std::vector<int32_t> pos32(g.S, 0);
        for (uint32_t t = 0; t < g.S && t < pos_i64.size(); ++t) pos32[t] = static_cast<int32_t>(pos_i64[t]);
        const uint32_t half_d = slab.rope_table.out_pairs;
        std::vector<float> cos_b(static_cast<size_t>(g.S) * half_d);
        std::vector<float> sin_b(static_cast<size_t>(g.S) * half_d);
        compute_ggml_rope_cos_sin_fast(slab.rope_table, pos32.data(), g.S, cos_b.data(), sin_b.data());

        auto mask_raw = fetch_tensor_as_f32_flat(g.kq_mask);
        const uint32_t m_cols = static_cast<uint32_t>(g.kq_mask->ne[0]);
        std::vector<float> mask_pad(static_cast<size_t>(g.S) * prog.kv_bucket, -1e9f);
        const uint32_t copy_c = std::min(m_cols, prog.kv_bucket);
        for (uint32_t q = 0; q < g.S; ++q) {
            for (uint32_t c = 0; c < copy_c; ++c) {
                const float v = mask_raw[static_cast<size_t>(q) * m_cols + c];
                mask_pad[static_cast<size_t>(q) * prog.kv_bucket + c] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
            }
        }

        auto upload_f32_dyn = [&](uint64_t off, const std::vector<float>& v) {
            const size_t bytes = v.size() * sizeof(float);
            uint8_t* m = mmap ? static_cast<uint8_t*>(prog.dyn_ion.map()) : nullptr;
            if (m) {
                std::memcpy(m + off, v.data(), bytes);
                prog.dyn_ion.flush(static_cast<size_t>(off), bytes);
            } else {
                prog.dyn_ion.upload(v.data(), bytes, static_cast<size_t>(off));
            }
        };
        upload_f32_dyn(prog.off_rope_cos, cos_b);
        upload_f32_dyn(prog.off_rope_sin, sin_b);
        upload_f32_dyn(prog.off_mask, mask_pad);
    }

    // 4. Launch NPU program(s)
    MultiFullnetRequest& req = ctx.launch_req;
    for (const auto& sp : prog.progs) {
        req.reset_keep_capacity();
        req.inputs.push_back({prog.act_ion.device_addr(), make_tagged_addr(4u, 0), 0});
        req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({prog.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
        if (slab.wslab.ion.valid()) {
            req.inputs.push_back({slab.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
        }
        req.inputs.push_back({prog.state_ion.device_addr(), make_tagged_addr(14u, 0), 0});
        req.inputs.push_back({slab.aux_ion.device_addr(), make_tagged_addr(19u, 0), 0});
        sp.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }

    // 5. Read back embeddings & all streaming state_out tensors
    {
        std::vector<float> out_f32(static_cast<size_t>(g.S) * g.out_dim);
        download_bf16_as_f32_slice(prog.act_ion, prog.off_out, out_f32.data(), out_f32.size(), mmap);
        if (ctx.debug) {
            fprintf(stderr,
                    "[cv84x6-lfm3a-enc] raw=(%u,%u) S=%u H=%u out=%u out[0..3]=(%.4f,%.4f,%.4f,%.4f)\n",
                    g.raw_frames, g.n_mel, g.S, g.H, g.out_dim,
                    out_f32.size() > 0 ? out_f32[0] : 0.f,
                    out_f32.size() > 1 ? out_f32[1] : 0.f,
                    out_f32.size() > 2 ? out_f32[2] : 0.f,
                    out_f32.size() > 3 ? out_f32[3] : 0.f);
        }
        store_f32_to_tensor(g.output_tensor, out_f32);

        if (g.state_in_pos && g.state_out_pos) {
            auto p = fetch_tensor_as_f32_flat(g.state_in_pos);
            if (!p.empty()) {
                p[0] += static_cast<float>(g.S);
                store_f32_to_tensor(g.state_out_pos, p);
            }
        }
        auto read_ds_right = [&](const MatchedStreamingLfmEncoder::StemStage& st, uint64_t base_off) {
            const size_t row_elems = static_cast<size_t>(st.in_f) * st.in_c;
            std::vector<float> fc(row_elems);
            download_bf16_as_f32_slice(prog.act_ion, base_off + static_cast<uint64_t>(st.in_t) * row_elems * 2ULL,
                                       fc.data(), row_elems, mmap);
            std::vector<float> cf(row_elems);
            for (uint32_t c = 0; c < st.in_c; ++c) {
                for (uint32_t f = 0; f < st.in_f; ++f) {
                    cf[static_cast<size_t>(c) * st.in_f + f] = fc[static_cast<size_t>(f) * st.in_c + c];
                }
            }
            store_f32_to_tensor(st.state_out, cf);
        };
        read_ds_right(g.stem[1], prog.off_ds1_in);
        read_ds_right(g.stem[2], prog.off_ds2_in);

        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            if (ly.is_shortconv) {
                const uint32_t d_conv = ly.conv_kernel - 1u;
                std::vector<float> tm(static_cast<size_t>(d_conv) * g.H);
                const size_t bytes = tm.size() * sizeof(float);
                const uint8_t* m = mmap ? static_cast<const uint8_t*>(prog.state_ion.map()) : nullptr;
                if (m) {
                    prog.state_ion.invalidate(static_cast<size_t>(prog.conv_state_offs[il]), bytes);
                    std::memcpy(tm.data(), m + prog.conv_state_offs[il], bytes);
                } else {
                    prog.state_ion.download(tm.data(), bytes, static_cast<size_t>(prog.conv_state_offs[il]));
                }
                std::vector<float> ch_major(tm.size());
                for (uint32_t ch = 0; ch < g.H; ++ch) {
                    for (uint32_t k = 0; k < d_conv; ++k) {
                        ch_major[static_cast<size_t>(ch) * d_conv + k] = tm[static_cast<size_t>(k) * g.H + ch];
                    }
                }
                store_f32_to_tensor(ly.state_out_conv, ch_major);
            } else {
                const size_t kv_elems = static_cast<size_t>(ly.kv_prefix) * ly.n_kv_heads * ly.head_dim;
                std::vector<float> ko(kv_elems), vo(kv_elems);
                download_bf16_as_f32_slice(prog.state_ion, prog.k_state_offs[il], ko.data(), kv_elems, mmap);
                download_bf16_as_f32_slice(prog.state_ion, prog.v_state_offs[il], vo.data(), kv_elems, mmap);
                store_f32_to_tensor(ly.state_out_k, ko);
                store_f32_to_tensor(ly.state_out_v, vo);
            }
        }
    }

    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ----------------------------------------------------------------------------
// 8b. Bidirectional Gated-Attention + 3D-Batched-Head Codebook Depthformer
//     (and tiny all-known codebook feedback embedding graph)
// ----------------------------------------------------------------------------
struct MatchedCodebookFeedbackOnly {
    const ggml_tensor* out_embd_w = nullptr;
    const ggml_tensor* inp_codes = nullptr;
    const ggml_tensor* fb_out = nullptr;
    uint32_t n_cb = 0, n_vocab = 0, H_out = 0;
};

bool match_codebook_feedback_chain(const ggml_tensor* fb_node, MatchedCodebookFeedbackOnly& fb) {
    fb = {};
    if (!fb_node || fb_node->ne[1] != 1 || fb_node->ne[2] != 1 || fb_node->ne[3] != 1) return false;
    const ggml_tensor* sr = ac_strip_reshape_cont(fb_node);
    if (!sr || sr->op != GGML_OP_SUM_ROWS || !sr->src[0]) return false;
    const ggml_tensor* tr = ac_strip_reshape_cont(sr->src[0]);
    if (!tr || tr->op != GGML_OP_TRANSPOSE || !tr->src[0]) return false;
    const ggml_tensor* gr = ac_strip_reshape_cont(tr->src[0]);
    if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[0] || !gr->src[1]) return false;
    const ggml_tensor* emb_3d = gr->src[0];
    const ggml_tensor* emb_leaf = ac_strip_reshape_cont(emb_3d);
    const ggml_tensor* codes = ac_strip_reshape_cont(gr->src[1]);
    if (!ac_is_leaf(emb_leaf) || !ac_is_leaf(codes) || codes->type != GGML_TYPE_I32) return false;
    if (emb_3d->ne[2] < 2 || emb_3d->ne[3] != 1 || codes->ne[0] != 1 || codes->ne[1] != emb_3d->ne[2]) return false;
    if (tr->ne[0] != emb_3d->ne[2] || tr->ne[1] != emb_3d->ne[0] ||
        sr->ne[0] != 1 || sr->ne[1] != emb_3d->ne[0] || fb_node->ne[0] != emb_3d->ne[0]) {
        return false;
    }
    fb.out_embd_w = emb_leaf;
    fb.inp_codes = codes;
    fb.fb_out = fb_node;
    fb.H_out = static_cast<uint32_t>(emb_3d->ne[0]);
    fb.n_vocab = static_cast<uint32_t>(emb_3d->ne[1]);
    fb.n_cb = static_cast<uint32_t>(emb_3d->ne[2]);
    return fb.H_out > 0 && fb.n_vocab > 0 && fb.n_cb >= 2u;
}

struct MatchedCodebookDepthformer {
    bool has_fb = false;
    MatchedCodebookFeedbackOnly fb;
    const ggml_tensor* inp_codes = nullptr;
    const ggml_tensor* h_state = nullptr;
    const ggml_tensor* inp_mask = nullptr;
    const ggml_tensor* positions = nullptr;
    bool pos_is_arange = false;
    float pos_arange_start = 0.0f;
    float pos_arange_step = 1.0f;
    float mask_scale = -1.0f;
    float mask_bias = 1.0f;
    const ggml_tensor* proj_in_w = nullptr;
    const ggml_tensor* proj_in_b = nullptr;
    const ggml_tensor* embd_w = nullptr; // 3D [H, n_vocab, n_cb]
    const ggml_tensor* mask_embd = nullptr;
    std::vector<MatchedAudioLfmLayer> layers;
    const ggml_tensor* norm_w = nullptr;
    float norm_eps = 1e-5f;
    const ggml_tensor* head_norm_w = nullptr; // 2D [H, n_cb]
    float head_norm_eps = 1e-5f;
    const ggml_tensor* logits_out = nullptr;
    uint32_t H = 0, H_in = 0, n_cb = 0, n_vocab = 0;
    uint64_t slab_hash = 0;
    AudioLfmSlabDesc slab_desc;
};

bool match_codebook_depthformer(ggml_cgraph* cg, MatchedCodebookDepthformer& out) {
    out = {};
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 30) return false;

    const ggml_tensor* last = ggml_graph_node(cg, n_nodes - 1);
    out.has_fb = match_codebook_feedback_chain(last, out.fb);

    // Locate logits_out: OUTPUT node (or last node when fb was split) whose op is 3D batched MUL_MAT(embd_w, reshape_3d(cur))
    const ggml_tensor* logits_mm = nullptr;
    for (int i = n_nodes - 1; i >= std::max(0, n_nodes - 16); --i) {
        const ggml_tensor* n = ggml_graph_node(cg, i);
        if (!n) continue;
        if (out.has_fb && n == last) continue;
        if (!((n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || i == n_nodes - 1)) continue;
        const ggml_tensor* mm = ac_strip_reshape_cont(n);
        if (mm && mm->op == GGML_OP_MUL_MAT && mm->src[0] && mm->src[1] &&
            ac_is_leaf(mm->src[0]) && mm->src[0]->ne[2] >= 2 && mm->src[0]->ne[3] == 1 &&
            (!out.has_fb || mm->src[0]->ne[2] == out.fb.n_cb)) {
            out.logits_out = n;
            logits_mm = mm;
            break;
        }
    }
    if (!logits_mm) return false;

    out.embd_w = logits_mm->src[0];
    out.H = static_cast<uint32_t>(out.embd_w->ne[0]);
    out.n_vocab = static_cast<uint32_t>(out.embd_w->ne[1]);
    out.n_cb = static_cast<uint32_t>(out.embd_w->ne[2]);
    if (out.H < 64u || (out.H % 64u) != 0 || out.n_vocab == 0 || out.n_cb < 2u) return false;

    // Per-codebook RMSNorm(head_norm_w [H, n_cb]) -> RMSNorm(norm_w [H])
    const ggml_tensor* hn_in = nullptr;
    if (!lfm_match_rmsnorm(logits_mm->src[1], hn_in, out.head_norm_w, out.head_norm_eps)) return false;
    if (out.head_norm_w->ne[0] != out.H || out.head_norm_w->ne[1] != out.n_cb) return false;
    const ggml_tensor* stack_out = nullptr;
    if (!lfm_match_rmsnorm(hn_in, stack_out, out.norm_w, out.norm_eps)) return false;
    if (out.norm_w->ne[0] != out.H) return false;

    const ggml_tensor* cur = stack_out;
    std::vector<MatchedAudioLfmLayer> rev_layers;
    while (rev_layers.size() < 32u) {
        MatchedAudioLfmLayer ly;
        const ggml_tensor* prev = nullptr;
        if (!match_audio_lfm_layer_backward(cg, n_nodes, cur, ly, prev)) break;
        if (ly.is_shortconv || ly.kv_prefix != 0u || ly.kq_mask != nullptr) return false;
        rev_layers.push_back(ly);
        cur = prev;
    }
    if (rev_layers.empty()) return false;
    out.layers.assign(rev_layers.rbegin(), rev_layers.rend());

    // Validate consistent position tensor and RoPE parameters across all layers.
    // Accepts either a leaf I32 position input or upstream cast(arange(start, stop, step), I32).
    out.positions = out.layers[0].positions;
    if (!out.positions || out.positions->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(out.positions) || out.positions->ne[0] != out.n_cb ||
        ggml_nelements(out.positions) != out.n_cb) {
        return false;
    }
    if (ac_is_leaf(out.positions)) {
        out.pos_is_arange = false;
    } else if (out.positions->op == GGML_OP_CPY && out.positions->src[0] &&
               out.positions->src[0]->op == GGML_OP_ARANGE &&
               out.positions->src[0]->type == GGML_TYPE_F32 &&
               ggml_is_contiguous(out.positions->src[0]) &&
               out.positions->src[0]->ne[0] == out.n_cb &&
               ggml_nelements(out.positions->src[0]) == out.n_cb) {
        const ggml_tensor* ar = out.positions->src[0];
        const float start = ac_op_f32(ar, 0);
        const float stop = ac_op_f32(ar, 1);
        const float step = ac_op_f32(ar, 2);
        if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step) ||
            step == 0.0f || !(stop > start)) {
            return false;
        }
        out.pos_is_arange = true;
        out.pos_arange_start = start;
        out.pos_arange_step = step;
    } else {
        return false;
    }
    for (size_t il = 1; il < out.layers.size(); ++il) {
        if (out.layers[il].positions != out.positions ||
            out.layers[il].head_dim != out.layers[0].head_dim ||
            !lfm_rope_specs_equal(out.layers[il].rope, out.layers[0].rope)) {
            return false;
        }
    }

    // Input fusion: ADD(proj_in(h_state)+b, ADD(MUL(GET_ROWS(embd_w, inp_codes), inp_mask), MUL(REPEAT(mask_embd), SCALE(inp_mask,s,b))))
    const ggml_tensor* inp_add = ac_strip_reshape_cont(cur);
    if (!inp_add || inp_add->op != GGML_OP_ADD || !inp_add->src[0] || !inp_add->src[1]) return false;
    if (inp_add->ne[0] != out.H || inp_add->ne[1] != out.n_cb ||
        inp_add->ne[2] != 1 || inp_add->ne[3] != 1) {
        return false;
    }

    auto try_match_proj_and_tok = [&](const ggml_tensor* proj_cand, const ggml_tensor* tok_add_cand) -> bool {
        if (!proj_cand || !tok_add_cand) return false;
        if (proj_cand->ne[0] != out.H || proj_cand->ne[1] != out.n_cb ||
            proj_cand->ne[2] != 1 || proj_cand->ne[3] != 1 || !ggml_is_contiguous(proj_cand)) {
            return false;
        }
        const ggml_tensor* hs = nullptr;
        if (!ac_match_linear(proj_cand, hs, out.proj_in_w, out.proj_in_b) || !out.proj_in_b) return false;
        if (!ac_is_leaf(hs) || out.proj_in_w->ne[1] != static_cast<int64_t>(out.H) * out.n_cb) return false;
        const ggml_tensor* ta = ac_strip_reshape_cont(tok_add_cand);
        if (!ta || ta->op != GGML_OP_ADD || !ta->src[0] || !ta->src[1]) return false;
        if (ta->ne[0] != out.H || ta->ne[1] != out.n_cb || ta->ne[2] != 1 || ta->ne[3] != 1) {
            return false;
        }
        auto match_tok_msk = [&](const ggml_tensor* t_cand, const ggml_tensor* m_cand) -> bool {
            const ggml_tensor* tm = ac_strip_reshape_cont(t_cand);
            const ggml_tensor* mm = ac_strip_reshape_cont(m_cand);
            if (!tm || tm->op != GGML_OP_MUL || !tm->src[0] || !tm->src[1] ||
                !mm || mm->op != GGML_OP_MUL || !mm->src[0] || !mm->src[1]) {
                return false;
            }
            if (tm->ne[0] != out.H || tm->ne[1] != out.n_cb || tm->ne[2] != 1 || tm->ne[3] != 1 ||
                mm->ne[0] != out.H || mm->ne[1] != out.n_cb || mm->ne[2] != 1 || mm->ne[3] != 1) {
                return false;
            }
            // Validate actual MUL broadcast axes & strides BEFORE stripping reshapes.
            const ggml_tensor* tok_arg = tm->src[0];
            const ggml_tensor* mask_arg = tm->src[1];
            const ggml_tensor* gr = ac_strip_reshape_cont(tok_arg);
            if (!gr || gr->op != GGML_OP_GET_ROWS) {
                tok_arg = tm->src[1];
                mask_arg = tm->src[0];
                gr = ac_strip_reshape_cont(tok_arg);
            }
            if (!gr || gr->op != GGML_OP_GET_ROWS || gr->src[0] != out.embd_w || !gr->src[1]) return false;
            if (tok_arg->ne[0] != out.H || tok_arg->ne[1] != out.n_cb ||
                tok_arg->ne[2] != 1 || tok_arg->ne[3] != 1 || !ggml_is_contiguous(tok_arg)) {
                return false;
            }
            if (mask_arg->type != GGML_TYPE_F32 || !ggml_is_contiguous(mask_arg) ||
                mask_arg->ne[0] != 1 || mask_arg->ne[1] != out.n_cb ||
                mask_arg->ne[2] != 1 || mask_arg->ne[3] != 1) {
                return false;
            }
            const ggml_tensor* im = ac_strip_reshape_cont(mask_arg);
            const ggml_tensor* codes = ac_strip_reshape_cont(gr->src[1]);
            if (!ac_is_leaf(codes) || codes->type != GGML_TYPE_I32 || codes->ne[0] != 1 || codes->ne[1] != out.n_cb) return false;
            if (out.has_fb && codes != out.fb.inp_codes) return false;
            if (!ac_is_leaf(im) || im->type != GGML_TYPE_F32 || im->ne[0] != 1 || im->ne[1] != out.n_cb) return false;

            const ggml_tensor* fill_arg = mm->src[0];
            const ggml_tensor* inv_arg = mm->src[1];
            const ggml_tensor* rep = ac_strip_reshape_cont(fill_arg);
            if (!rep || rep->op != GGML_OP_REPEAT) {
                fill_arg = mm->src[1];
                inv_arg = mm->src[0];
                rep = ac_strip_reshape_cont(fill_arg);
            }
            if (!rep || rep->op != GGML_OP_REPEAT || !ac_is_leaf(rep->src[0])) return false;
            if (fill_arg->ne[0] != out.H || fill_arg->ne[1] != out.n_cb ||
                fill_arg->ne[2] != 1 || fill_arg->ne[3] != 1 || !ggml_is_contiguous(fill_arg)) {
                return false;
            }
            if (rep->ne[0] != out.H || rep->ne[1] != out.n_cb ||
                rep->ne[2] != 1 || rep->ne[3] != 1 ||
                rep->src[0]->ne[0] != out.H || rep->src[0]->ne[1] != 1 ||
                rep->src[0]->ne[2] != 1 || rep->src[0]->ne[3] != 1 ||
                !ggml_is_contiguous(rep->src[0])) {
                return false;
            }
            if (inv_arg->type != GGML_TYPE_F32 || !ggml_is_contiguous(inv_arg) ||
                inv_arg->ne[0] != 1 || inv_arg->ne[1] != out.n_cb ||
                inv_arg->ne[2] != 1 || inv_arg->ne[3] != 1) {
                return false;
            }
            const ggml_tensor* sc = ac_strip_reshape_cont(inv_arg);
            if (!sc || sc->op != GGML_OP_SCALE || !sc->src[0] ||
                sc->ne[0] != 1 || sc->ne[1] != out.n_cb || sc->ne[2] != 1 || sc->ne[3] != 1 ||
                sc->src[0]->ne[0] != 1 || sc->src[0]->ne[1] != out.n_cb ||
                sc->src[0]->ne[2] != 1 || sc->src[0]->ne[3] != 1 ||
                ac_strip_reshape_cont(sc->src[0]) != im) {
                return false;
            }
            const float m_scale = ac_op_f32(sc, 0);
            const float m_bias = ac_op_f32(sc, 1);
            if (!std::isfinite(m_scale) || !std::isfinite(m_bias)) return false;
            out.inp_codes = codes;
            out.h_state = hs;
            out.inp_mask = im;
            out.mask_embd = rep->src[0];
            out.mask_scale = m_scale;
            out.mask_bias = m_bias;
            out.H_in = static_cast<uint32_t>(out.proj_in_w->ne[0]);
            return (out.H_in % 16u) == 0;
        };
        return match_tok_msk(ta->src[0], ta->src[1]) || match_tok_msk(ta->src[1], ta->src[0]);
    };
    if (!try_match_proj_and_tok(inp_add->src[0], inp_add->src[1]) &&
        !try_match_proj_and_tok(inp_add->src[1], inp_add->src[0])) {
        return false;
    }

    // Verify 100% of cgraph nodes and explicit OUTPUT tensors are covered.
    std::vector<const ggml_tensor*> cov_outs = {out.logits_out};
    if (out.has_fb) cov_outs.push_back(out.fb.fb_out);
    std::vector<const ggml_tensor*> exp_leaves = {
        out.inp_codes, out.h_state, out.inp_mask,
        out.proj_in_w, out.proj_in_b, out.embd_w, out.mask_embd,
        out.norm_w, out.head_norm_w,
    };
    if (!out.pos_is_arange) exp_leaves.push_back(out.positions);
    if (out.has_fb) exp_leaves.push_back(out.fb.out_embd_w);
    for (const auto& ly : out.layers) {
        exp_leaves.push_back(ly.ln1_w);
        exp_leaves.push_back(ly.attn_post_w);
        exp_leaves.push_back(ly.ln2_w);
        exp_leaves.push_back(ly.ffn_gate_w);
        exp_leaves.push_back(ly.ffn_up_w);
        exp_leaves.push_back(ly.ffn_down_w);
        exp_leaves.push_back(ly.ffn_post_w);
        exp_leaves.push_back(ly.q_w);
        exp_leaves.push_back(ly.k_w);
        exp_leaves.push_back(ly.v_w);
        exp_leaves.push_back(ly.o_w);
        exp_leaves.push_back(ly.q_norm_w);
        exp_leaves.push_back(ly.k_norm_w);
        exp_leaves.push_back(ly.attn_gate_w);
    }
    if (!lfm_verify_full_graph_coverage(cg, cov_outs, exp_leaves)) return false;

    // Complete slab descriptor covering every weight tensor, optional feedback table,
    // head norm, layout, buffer lifecycle/generation, and scalar params.
    AudioLfmSlabDesc desc;
    desc.kind = 2u;
    desc.params = {
        out.layers.size(), out.H, out.H_in, out.n_cb, out.n_vocab,
        out.has_fb ? 1ULL : 0ULL,
        out.has_fb ? static_cast<uint64_t>(out.fb.H_out) : 0ULL,
        out.has_fb ? static_cast<uint64_t>(out.fb.n_vocab) : 0ULL,
        out.has_fb ? static_cast<uint64_t>(out.fb.n_cb) : 0ULL,
        lfm_f32_bits(out.norm_eps), lfm_f32_bits(out.head_norm_eps),
    };
    bool ok = true;
    ok = ok && lfm_add_tensor_key(desc, out.proj_in_w);
    ok = ok && lfm_add_tensor_key(desc, out.proj_in_b);
    ok = ok && lfm_add_tensor_key(desc, out.embd_w);
    ok = ok && lfm_add_tensor_key(desc, out.mask_embd);
    ok = ok && lfm_add_tensor_key(desc, out.norm_w);
    ok = ok && lfm_add_tensor_key(desc, out.head_norm_w);
    ok = ok && lfm_add_tensor_key(desc, out.has_fb ? out.fb.out_embd_w : nullptr, true);
    for (const auto& ly : out.layers) {
        lfm_append_layer_desc(desc, ly, ok);
    }
    if (!ok) return false;
    out.slab_hash = lfm_hash_slab_desc(desc);
    out.slab_desc = std::move(desc);
    return true;
}

bool try_execute_audio_codebook_depthformer(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    // Fast path 1: all_known tiny feedback-only graph (<= 10 nodes), or split SUM_ROWS(CONT(TRANSPOSE(x))) tail
    if (n_nodes <= 10) {
        const ggml_tensor* last = ggml_graph_node(cgraph, n_nodes - 1);
        MatchedCodebookFeedbackOnly fb;
        if (match_codebook_feedback_chain(last, fb) &&
            lfm_verify_full_graph_coverage(cgraph, {fb.fb_out}, {fb.out_embd_w, fb.inp_codes})) {
            BufferContext* wbuf = find_buffer(fb.out_embd_w->buffer);
            if (!wbuf) return false;
            const bool is_immutable_weights =
                fb.out_embd_w->buffer &&
                ggml_backend_buffer_get_usage(fb.out_embd_w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            std::vector<float> fresh_tbl;
            const std::vector<float>* tbl_ptr = nullptr;
            auto& cs = get_conformer_state(ctx);
            std::unique_lock<std::mutex> cache_lk(cs.audio_lfm_mu, std::defer_lock);
            if (is_immutable_weights) {
                AudioLfmSlabDesc fdesc;
                fdesc.kind = 4u;
                fdesc.params = {fb.H_out, fb.n_vocab, fb.n_cb};
                if (!lfm_add_tensor_key(fdesc, fb.out_embd_w)) return false;
                const uint64_t fkey = lfm_hash_slab_desc(fdesc);
                cache_lk.lock();
                auto sit = cs.audio_lfm_slabs.find(fkey);
                if (sit != cs.audio_lfm_slabs.end() && !(sit->second.desc == fdesc)) {
                    lfm_evict_slab_locked(cs, fkey);
                    sit = cs.audio_lfm_slabs.end();
                }
                if (sit == cs.audio_lfm_slabs.end()) {
                    AudioLfmModelSlab slab;
                    slab.desc = std::move(fdesc);
                    slab.slab_id = cs.next_audio_lfm_slab_id++;
                    slab.host_out_embd_w = fetch_tensor_as_f32_flat(fb.out_embd_w);
                    slab.n_cb = fb.n_cb;
                    slab.n_vocab = fb.n_vocab;
                    slab.H = fb.H_out;
                    sit = cs.audio_lfm_slabs.emplace(fkey, std::move(slab)).first;
                    cs.audio_lfm_slab_lru.push_back(fkey);
                    lfm_enforce_cache_budget_locked(cs, fkey);
                }
                tbl_ptr = &sit->second.host_out_embd_w;
            } else {
                // Mutable non-WEIGHTS buffer: read fresh every execution, never cache by address.
                fresh_tbl = fetch_tensor_as_f32_flat(fb.out_embd_w);
                tbl_ptr = &fresh_tbl;
            }
            const auto& tbl = *tbl_ptr;
            const size_t expected_tbl_elems =
                static_cast<size_t>(fb.n_cb) * fb.n_vocab * fb.H_out;
            if (tbl.size() < expected_tbl_elems) return false;
            auto codes = fetch_tensor_i64_flat(fb.inp_codes);
            if (codes.size() < fb.n_cb) return false;
            std::vector<float> sum_fb(fb.H_out, 0.0f);
            for (uint32_t cb = 0; cb < fb.n_cb; ++cb) {
                const int64_t c = codes[cb];
                if (c < 0 || c >= static_cast<int64_t>(fb.n_vocab)) return false;
                const float* row = tbl.data() + (static_cast<size_t>(cb) * fb.n_vocab + static_cast<size_t>(c)) * fb.H_out;
                for (uint32_t d = 0; d < fb.H_out; ++d) sum_fb[d] += row[d];
            }
            store_f32_to_tensor(fb.fb_out, sum_fb);
            // Host CPU accumulation: never report as llm_fused!
            ctx.stats.cpu_fallback_ops += static_cast<uint64_t>(n_nodes);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }
        // Split feedback tail: RESHAPE(SUM_ROWS(CONT(TRANSPOSE(x)))) where x is [H, n_cb] F32 true leaf
        if (last && last->ne[1] == 1 && last->ne[2] == 1 && last->ne[3] == 1) {
            const ggml_tensor* sr = ac_strip_reshape_cont(last);
            if (sr && sr->op == GGML_OP_SUM_ROWS && sr->src[0]) {
                const ggml_tensor* tr = ac_strip_reshape_cont(sr->src[0]);
                if (tr && tr->op == GGML_OP_TRANSPOSE && tr->src[0]) {
                    const ggml_tensor* x = tr->src[0];
                    if (ac_is_leaf(x) && x->type == GGML_TYPE_F32 && x->ne[0] == last->ne[0] &&
                        x->ne[1] >= 2 && x->ne[2] == 1 && x->ne[3] == 1 &&
                        tr->ne[0] == x->ne[1] && tr->ne[1] == x->ne[0] &&
                        sr->ne[0] == 1 && sr->ne[1] == x->ne[0] &&
                        lfm_verify_full_graph_coverage(cgraph, {last}, {x})) {
                        const uint32_t H_out = static_cast<uint32_t>(x->ne[0]);
                        const uint32_t n_cb = static_cast<uint32_t>(x->ne[1]);
                        auto x_f32 = fetch_tensor_as_f32_flat(x);
                        if (x_f32.size() >= static_cast<size_t>(H_out) * n_cb) {
                            std::vector<float> sum_fb(H_out, 0.0f);
                            for (uint32_t cb = 0; cb < n_cb; ++cb) {
                                const float* row = x_f32.data() + static_cast<size_t>(cb) * H_out;
                                for (uint32_t d = 0; d < H_out; ++d) sum_fb[d] += row[d];
                            }
                            store_f32_to_tensor(last, sum_fb);
                            // Host CPU accumulation: never report as llm_fused!
                            ctx.stats.cpu_fallback_ops += static_cast<uint64_t>(n_nodes);
                            out_status = GGML_STATUS_SUCCESS;
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    // Fast path 2: Full MaskGIT Depthformer (1-Launch NPU)
    MatchedCodebookDepthformer g;
    if (!match_codebook_depthformer(cgraph, g)) return false;

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;
    const uint32_t nc = rt->num_cores();
    if ((g.H % (nc * 16u)) != 0 || (g.H_in % 16u) != 0) return false;
    for (const auto& ly : g.layers) {
        if ((ly.ffn_size % (nc * 16u)) != 0) return false;
    }

    ggml_backend_buffer_t w_ggml_buf = g.norm_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return false;

    auto& cs = get_conformer_state(ctx);
    std::lock_guard<std::mutex> cache_lk(cs.audio_lfm_mu);
    const uint64_t slab_key = g.slab_hash;
    const bool mmap = ctx.opt_mmap_ion;

    constexpr uint8_t kTagAct = 4u;
    constexpr uint8_t kTagDyn = 10u;
    constexpr uint8_t kTagPadW = 16u;
    constexpr uint8_t kTagAux = 19u;

    auto sit = cs.audio_lfm_slabs.find(slab_key);
    if (sit != cs.audio_lfm_slabs.end() && !(sit->second.desc == g.slab_desc)) {
        lfm_evict_slab_locked(cs, slab_key);
        sit = cs.audio_lfm_slabs.end();
    }
    if (sit == cs.audio_lfm_slabs.end()) {
        AudioLfmModelSlab slab;
        slab.desc = g.slab_desc;
        slab.slab_id = cs.next_audio_lfm_slab_id++;
        slab.H = g.H;
        slab.n_cb = g.n_cb;
        slab.n_vocab = g.n_vocab;
        slab.vocab_pad = align_up_u32(g.n_vocab, 64u);

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 7u + 2u);
        wreqs.push_back({g.proj_in_w, 0u});
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.q_w, 0u});
            wreqs.push_back({ly.k_w, 0u});
            wreqs.push_back({ly.v_w, 0u});
            wreqs.push_back({ly.o_w, 0u});
            wreqs.push_back({ly.ffn_gate_w, 0u});
            wreqs.push_back({ly.ffn_up_w, 0u});
            wreqs.push_back({ly.ffn_down_w, 0u});
            if (ly.attn_gate_w && (ly.attn_gate_w->ne[1] % 64) == 0) {
                wreqs.push_back({ly.attn_gate_w, 0u});
            }
        }
        for (const auto& wr : wreqs) {
            if (!wr.first || wr.first->buffer != w_ggml_buf) return false;
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, slab_key, slab.wslab)) return false;

        std::vector<uint8_t> aux_buf;
        uint64_t aux_cur = 0;
        auto stage_f32 = [&](const ggml_tensor* t) -> uint64_t {
            if (!t) return 0ULL;
            auto v = fetch_tensor_as_f32_flat(t);
            aux_cur = align_up_sz(static_cast<size_t>(aux_cur), 256u);
            const uint64_t off = aux_cur;
            aux_buf.resize(static_cast<size_t>(off + v.size() * sizeof(float)), 0u);
            std::memcpy(aux_buf.data() + off, v.data(), v.size() * sizeof(float));
            aux_cur += v.size() * sizeof(float);
            return off;
        };

        std::vector<uint8_t> pad_buf;
        uint64_t pad_cur = 0;

        slab.off_proj_in_b = stage_f32(g.proj_in_b);
        slab.off_post_ln_w = stage_f32(g.norm_w);
        slab.off_head_norm_w = stage_f32(g.head_norm_w);

        slab.layer_offs.resize(g.layers.size());
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto& lo = slab.layer_offs[il];
            lo.ln1_w = stage_f32(ly.ln1_w);
            lo.attn_post_w = stage_f32(ly.attn_post_w);
            lo.ln2_w = stage_f32(ly.ln2_w);
            lo.ffn_post_w = stage_f32(ly.ffn_post_w);
            lo.q_nw = stage_f32(ly.q_norm_w);
            lo.k_nw = stage_f32(ly.k_norm_w);
            if (ly.attn_gate_w && (ly.attn_gate_w->ne[1] % 64) != 0) {
                const uint32_t g_pad = align_up_u32(static_cast<uint32_t>(ly.attn_gate_w->ne[1]), 64u);
                if (!lfm_stage_padded_weight_slice(wbuf, ly.attn_gate_w, 0u, g_pad, kTagPadW,
                                                   pad_buf, pad_cur, lo.attn_gate_mat)) {
                    return false;
                }
                lo.has_padded_gate = true;
            }
        }
        build_rope_freq_table(g.layers[0].rope, nullptr, g.layers[0].head_dim, slab.rope_table);

        // Stage 3D batched output head embd_w [H, n_vocab, n_cb] as n_cb 64-aligned slices in pad_w_ion
        slab.head_cb_mats.resize(g.n_cb);
        for (uint32_t cb = 0; cb < g.n_cb; ++cb) {
            if (!lfm_stage_padded_weight_slice(wbuf, g.embd_w, cb, slab.vocab_pad, kTagPadW,
                                               pad_buf, pad_cur, slab.head_cb_mats[cb])) {
                return false;
            }
        }

        // Cache host lookup tables for tiny 12-row input token/mask + optional feedback sum (< 5 us per pass)
        slab.host_embd_w = fetch_tensor_as_f32_flat(g.embd_w);
        if (g.has_fb) {
            slab.host_out_embd_w = fetch_tensor_as_f32_flat(g.fb.out_embd_w);
        }
        slab.host_mask_embd = fetch_tensor_as_f32_flat(g.mask_embd);

        aux_buf.resize(align_up_sz(std::max<size_t>(aux_buf.size(), 4096u), 4096u), 0u);
        slab.aux_ion = rt->alloc_ion(aux_buf.size());
        slab.aux_ion.upload(aux_buf.data(), aux_buf.size(), 0);

        pad_buf.resize(align_up_sz(std::max<size_t>(pad_buf.size(), 4096u), 4096u), 0u);
        slab.pad_w_ion = rt->alloc_ion(pad_buf.size());
        slab.pad_w_ion.upload(pad_buf.data(), pad_buf.size(), 0);
        slab.ion_bytes = lfm_slab_ion_bytes(slab);

        sit = cs.audio_lfm_slabs.emplace(slab_key, std::move(slab)).first;
        cs.audio_lfm_slab_lru.push_back(slab_key);
        lfm_enforce_cache_budget_locked(cs, slab_key);
    }
    const auto& slab = sit->second;

    // 2. Build/reuse compiled 1-Launch program (S = n_cb is constant!)
    uint64_t pkey = mix_hash(slab_key, 0xDE974F00ULL);
    pkey = mix_hash(pkey, slab.slab_id);
    pkey = mix_hash(pkey, (static_cast<uint64_t>(nc) << 8) | rt->core_start());
    auto pit = cs.audio_lfm_progs.find(pkey);
    if (pit == cs.audio_lfm_progs.end()) {
        if (cs.audio_lfm_progs.size() >= ConformerBackendState::kMaxAudioLfmProgs &&
            !cs.audio_lfm_prog_lru.empty()) {
            cs.audio_lfm_progs.erase(cs.audio_lfm_prog_lru.front());
            cs.audio_lfm_prog_lru.pop_front();
        }
        AudioLfmProg prog;
        prog.owner_slab_key = slab_key;
        prog.owner_slab_id = slab.slab_id;
        prog.S = g.n_cb;
        prog.num_cores = nc;
        prog.core_start = rt->core_start();

        const uint32_t S = g.n_cb;
        const uint32_t H = g.H;
        const uint32_t D = g.layers[0].head_dim;
        const uint32_t q_dim = g.layers[0].n_heads * D;
        const uint32_t kv_dim = g.layers[0].n_kv_heads * D;
        const uint32_t gate_dim = align_up_u32(g.layers[0].n_heads, 64u);
        uint32_t max_ffn = 0;
        for (const auto& ly : g.layers) max_ffn = std::max(max_ffn, ly.ffn_size);
        uint32_t kv_bucket = 0, b_kv = 0;
        plan_bidir_attention_scratch(S, D, kv_bucket, b_kv);
        prog.kv_bucket = kv_bucket;

        uint64_t acur = 0;
        auto alloc_a = [&](uint64_t b) {
            const uint64_t o = acur;
            acur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(b, 4096ULL)), 4096u);
            return o;
        };
        const uint64_t off_in = alloc_a(static_cast<uint64_t>(g.H_in) * 2ULL);
        const uint64_t off_add_in = alloc_a(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t off_hidden = alloc_a(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t off_norm = alloc_a(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t off_q = alloc_a(static_cast<uint64_t>(S) * q_dim * 2ULL);
        const uint64_t off_k = alloc_a(static_cast<uint64_t>(S) * kv_dim * 2ULL);
        const uint64_t off_v = alloc_a(static_cast<uint64_t>(S) * kv_dim * 2ULL);
        const uint64_t off_gate = alloc_a(static_cast<uint64_t>(S) * gate_dim * 2ULL);
        const uint64_t off_k_scr = alloc_a(static_cast<uint64_t>(kv_bucket) * kv_dim * 2ULL);
        const uint64_t off_v_scr = alloc_a(static_cast<uint64_t>(kv_bucket) * kv_dim * 2ULL);
        const uint64_t off_attn_out = alloc_a(static_cast<uint64_t>(S) * std::max(q_dim, H) * 2ULL);
        const uint64_t off_proj_tmp = alloc_a(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t off_ffn_gate = alloc_a(static_cast<uint64_t>(S) * max_ffn * 2ULL);
        const uint64_t off_ffn_up = alloc_a(static_cast<uint64_t>(S) * max_ffn * 2ULL);
        const uint64_t off_out = alloc_a(static_cast<uint64_t>(S) * slab.vocab_pad * 2ULL);

        prog.off_in = off_in;
        prog.off_add_in = off_add_in;
        prog.off_out = off_out;
        prog.act_ion = rt->alloc_ion(static_cast<size_t>(acur));
        if (mmap) prog.act_ion.map();

        // Dyn ION: RoPE cos/sin uploaded dynamically from g.positions per call; bidirectional mask is constant.
        uint64_t dcur = 0;
        prog.off_rope_cos = dcur;
        dcur += align_up_sz(static_cast<size_t>(S) * (D / 2u) * sizeof(float), 4096u);
        prog.off_rope_sin = dcur;
        dcur += align_up_sz(static_cast<size_t>(S) * (D / 2u) * sizeof(float), 4096u);
        prog.off_mask = dcur;
        dcur += align_up_sz(static_cast<size_t>(S) * kv_bucket * sizeof(float), 4096u);
        prog.dyn_ion = rt->alloc_ion(static_cast<size_t>(std::max<uint64_t>(dcur, 4096ULL)));
        if (mmap) prog.dyn_ion.map();
        std::vector<float> mask_pad(static_cast<size_t>(S) * kv_bucket, -1e9f);
        for (uint32_t q = 0; q < S; ++q) {
            for (uint32_t c = 0; c < S; ++c) mask_pad[static_cast<size_t>(q) * kv_bucket + c] = 0.0f;
        }
        prog.dyn_ion.upload(mask_pad.data(), mask_pad.size() * sizeof(float), static_cast<size_t>(prog.off_mask));

        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x28u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());

        // 1. proj_in: [1, H_in] -> [1, n_cb * H] (+ bias), viewed as [n_cb, H]
        lfm_emit_linear(cmd, 1u, off_in, off_hidden,
                        find_whisper_mat(slab.wslab, wbuf, g.proj_in_w),
                        kTagAct, kTagAux, slab.off_proj_in_b, true, take_msg);
        // 2. cur = proj_in_out + (tok + msk)
        {
            ResidualAddConfig ra;
            ra.M = S; ra.hidden = H;
            ra.tag_a = kTagAct; ra.offset_a = off_hidden;
            ra.tag_b = kTagAct; ra.offset_b = off_add_in;
            ra.tag_output = kTagAct; ra.offset_output = off_hidden;
            ra.emit_end_barrier = true; ra.barrier_msg_id = take_msg();
            emit_residual_add_4core(cmd, ra);
        }
        // 3. N bidirectional gated-attention layers
        const std::vector<uint64_t> empty_st(g.layers.size(), 0ULL);
        lfm_emit_layers(*rt, mmap, cmd, prog.progs, g.layers, slab, wbuf,
                        S, H, kv_bucket,
                        kTagAct, kTagAux, kTagAct, kTagDyn,
                        off_hidden, off_norm, 0ULL,
                        off_q, off_k, off_v, off_gate, off_k_scr, off_v_scr,
                        off_attn_out, off_proj_tmp, off_ffn_gate, off_ffn_up,
                        prog.off_rope_cos, prog.off_rope_sin, prog.off_mask,
                        empty_st, empty_st, empty_st,
                        take_msg);
        // 4. Shared output RMSNorm + per-codebook RMSNorm + 12x batched output matmuls
        {
            RmsNormConfig rn;
            rn.M = S; rn.hidden = H; rn.eps = g.norm_eps; rn.has_weight = true;
            rn.tag_input = kTagAct; rn.offset_input = off_hidden;
            rn.tag_weight = kTagAux; rn.offset_weight = slab.off_post_ln_w;
            rn.tag_output = kTagAct; rn.offset_output = off_norm;
            rn.emit_end_barrier = true; rn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, rn);
        }
        for (uint32_t cb = 0; cb < S; ++cb) {
            RmsNormConfig hrn;
            hrn.M = 1u; hrn.hidden = H; hrn.eps = g.head_norm_eps; hrn.has_weight = true;
            hrn.tag_input = kTagAct; hrn.offset_input = off_norm + static_cast<uint64_t>(cb) * H * 2ULL;
            hrn.tag_weight = kTagAux; hrn.offset_weight = slab.off_head_norm_w + static_cast<uint64_t>(cb) * H * 4ULL;
            hrn.tag_output = kTagAct; hrn.offset_output = off_hidden + static_cast<uint64_t>(cb) * H * 2ULL;
            hrn.emit_end_barrier = true; hrn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, hrn);
        }
        for (uint32_t cb = 0; cb < S; ++cb) {
            lfm_emit_linear(cmd, 1u,
                            off_hidden + static_cast<uint64_t>(cb) * H * 2ULL,
                            off_out + static_cast<uint64_t>(cb) * slab.vocab_pad * 2ULL,
                            slab.head_cb_mats[cb],
                            kTagAct, kTagAux, 0ULL, false, take_msg);
        }

        cmd.finalize();
        prog.progs.push_back(detail::StaticProgram::upload(*rt, cmd, mmap));
        prog.ion_bytes = lfm_prog_ion_bytes(prog);
        pit = cs.audio_lfm_progs.emplace(pkey, std::move(prog)).first;
        cs.audio_lfm_prog_lru.push_back(pkey);
        lfm_enforce_cache_budget_locked(cs, slab_key);
    }
    auto& prog = pit->second;

    // 3. Stage h_state, dynamic RoPE positions, tok+msk, and optional tiny fb on host
    auto hs_f32 = fetch_tensor_as_f32_flat(g.h_state);
    auto codes = fetch_tensor_i64_flat(g.inp_codes);
    auto mask_f32 = fetch_tensor_as_f32_flat(g.inp_mask);
    std::vector<int32_t> pos32(g.n_cb, 0);
    if (g.pos_is_arange) {
        for (uint32_t i = 0; i < g.n_cb; ++i) {
            pos32[i] = static_cast<int32_t>(g.pos_arange_start + static_cast<float>(i) * g.pos_arange_step);
        }
    } else {
        auto pos_i64 = fetch_tensor_i64_flat(g.positions);
        if (pos_i64.size() < g.n_cb) return false;
        for (uint32_t i = 0; i < g.n_cb; ++i) pos32[i] = static_cast<int32_t>(pos_i64[i]);
    }
    if (hs_f32.size() < g.H_in || codes.size() < g.n_cb || mask_f32.size() < g.n_cb) {
        return false;
    }
    if (g.has_fb) {
        const size_t exp_fb_elems =
            static_cast<size_t>(g.fb.n_cb) * g.fb.n_vocab * g.fb.H_out;
        if (slab.host_out_embd_w.size() < exp_fb_elems) {
            return false; // Never silently emit zero feedback when feedback table is missing
        }
    }

    // Upload dynamic RoPE cos/sin from actual g.positions tensor every call
    {
        const uint32_t half_d = slab.rope_table.out_pairs;
        std::vector<float> cos_b(static_cast<size_t>(g.n_cb) * half_d);
        std::vector<float> sin_b(static_cast<size_t>(g.n_cb) * half_d);
        compute_ggml_rope_cos_sin_fast(slab.rope_table, pos32.data(), g.n_cb, cos_b.data(), sin_b.data());
        auto upload_f32_dyn = [&](uint64_t off, const std::vector<float>& v) {
            const size_t bytes = v.size() * sizeof(float);
            uint8_t* m = mmap ? static_cast<uint8_t*>(prog.dyn_ion.map()) : nullptr;
            if (m) {
                std::memcpy(m + off, v.data(), bytes);
                prog.dyn_ion.flush(static_cast<size_t>(off), bytes);
            } else {
                prog.dyn_ion.upload(v.data(), bytes, static_cast<size_t>(off));
            }
        };
        upload_f32_dyn(prog.off_rope_cos, cos_b);
        upload_f32_dyn(prog.off_rope_sin, sin_b);
    }

    upload_f32_as_bf16_slice(prog.act_ion, prog.off_in, hs_f32.data(), g.H_in, mmap);

    std::vector<float> add_f32(static_cast<size_t>(g.n_cb) * g.H, 0.0f);
    std::vector<float> sum_fb(g.has_fb ? g.fb.H_out : 0u, 0.0f);
    for (uint32_t cb = 0; cb < g.n_cb; ++cb) {
        const int64_t c = codes[cb];
        if (c < 0 || c >= static_cast<int64_t>(g.n_vocab)) return false;
        const float m = mask_f32[cb];
        const float inv_m = m * g.mask_scale + g.mask_bias;
        const float* erow = slab.host_embd_w.data() + (static_cast<size_t>(cb) * g.n_vocab + static_cast<size_t>(c)) * g.H;
        float* dst = add_f32.data() + static_cast<size_t>(cb) * g.H;
        for (uint32_t d = 0; d < g.H; ++d) {
            dst[d] = erow[d] * m + slab.host_mask_embd[d] * inv_m;
        }
        if (g.has_fb) {
            const float* frow = slab.host_out_embd_w.data() +
                                (static_cast<size_t>(cb) * g.fb.n_vocab + static_cast<size_t>(c)) * g.fb.H_out;
            for (uint32_t d = 0; d < g.fb.H_out; ++d) sum_fb[d] += frow[d];
        }
    }
    upload_f32_as_bf16_slice(prog.act_ion, prog.off_add_in, add_f32.data(), add_f32.size(), mmap);

    // 4. Launch single NPU program
    MultiFullnetRequest& req = ctx.launch_req;
    for (const auto& sp : prog.progs) {
        req.reset_keep_capacity();
        req.inputs.push_back({prog.act_ion.device_addr(), make_tagged_addr(kTagAct, 0), 0});
        req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({prog.dyn_ion.device_addr(), make_tagged_addr(kTagDyn, 0), 0});
        if (slab.wslab.ion.valid()) {
            req.inputs.push_back({slab.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
        }
        req.inputs.push_back({slab.pad_w_ion.device_addr(), make_tagged_addr(kTagPadW, 0), 0});
        req.inputs.push_back({slab.aux_ion.device_addr(), make_tagged_addr(kTagAux, 0), 0});
        sp.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }

    // 5. Read back logits [n_cb, n_vocab] (unpadding from vocab_pad) + optional fb
    std::vector<float> logits_pad(static_cast<size_t>(g.n_cb) * slab.vocab_pad);
    download_bf16_as_f32_slice(prog.act_ion, prog.off_out, logits_pad.data(), logits_pad.size(), mmap);
    std::vector<float> logits_out(static_cast<size_t>(g.n_cb) * g.n_vocab);
    for (uint32_t cb = 0; cb < g.n_cb; ++cb) {
        std::memcpy(logits_out.data() + static_cast<size_t>(cb) * g.n_vocab,
                    logits_pad.data() + static_cast<size_t>(cb) * slab.vocab_pad,
                    g.n_vocab * sizeof(float));
    }
    store_f32_to_tensor(g.logits_out, logits_out);
    if (g.has_fb) {
        store_f32_to_tensor(g.fb.fb_out, sum_fb);
    }

    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ----------------------------------------------------------------------------
// 8c. Streaming FSQ + Hybrid ShortConv/Gated-SWA Codec Waveform Decoder
// ----------------------------------------------------------------------------
struct MatchedStreamingLfmCodec {
    const ggml_tensor* inp_codes = nullptr;
    const ggml_tensor* quant_cb_w = nullptr;
    const ggml_tensor* quant_out_w = nullptr;
    const ggml_tensor* quant_out_b = nullptr;
    const ggml_tensor* in_proj_w = nullptr;
    const ggml_tensor* in_proj_b = nullptr;
    const ggml_tensor* state_in_pos = nullptr;
    const ggml_tensor* state_out_pos = nullptr;
    const ggml_tensor* positions = nullptr;
    const ggml_tensor* kq_mask = nullptr;
    std::vector<MatchedAudioLfmLayer> layers;
    const ggml_tensor* out_norm_w = nullptr;
    float out_norm_eps = 1e-5f;
    const ggml_tensor* out_proj_w = nullptr;
    const ggml_tensor* out_proj_b = nullptr;
    const ggml_tensor* out_feats = nullptr;
    uint32_t n_frames = 0, n_fs = 0, S = 0, H = 0, out_dim = 0, n_cb = 0, n_lvl = 0;
    uint64_t slab_hash = 0;
    AudioLfmSlabDesc slab_desc;
};

bool match_streaming_lfm_codec(ggml_cgraph* cg, MatchedStreamingLfmCodec& out) {
    out = {};
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 50) return false;

    const ggml_tensor* last = ggml_graph_node(cg, n_nodes - 1);
    if (!last || last->ne[2] != 1 || last->ne[3] != 1) return false;

    const ggml_tensor* op_in = nullptr;
    if (!ac_match_linear(last, op_in, out.out_proj_w, out.out_proj_b) || !out.out_proj_b) return false;
    const ggml_tensor* stack_out = nullptr;
    if (!lfm_match_rmsnorm(op_in, stack_out, out.out_norm_w, out.out_norm_eps)) return false;

    out.out_feats = last;
    out.H = static_cast<uint32_t>(out.out_norm_w->ne[0]);
    out.out_dim = static_cast<uint32_t>(out.out_proj_w->ne[1]);
    out.S = static_cast<uint32_t>(last->ne[1]);
    if (out.H < 64u || (out.H % 64u) != 0 || out.S == 0 || out.out_dim == 0) return false;

    const ggml_tensor* cur = stack_out;
    std::vector<MatchedAudioLfmLayer> rev_layers;
    while (rev_layers.size() < 32u) {
        MatchedAudioLfmLayer ly;
        const ggml_tensor* prev = nullptr;
        if (!match_audio_lfm_layer_backward(cg, n_nodes, cur, ly, prev)) break;
        rev_layers.push_back(ly);
        cur = prev;
    }
    if (rev_layers.empty()) return false;
    out.layers.assign(rev_layers.rbegin(), rev_layers.rend());

    bool has_sc = false, has_attn = false;
    const MatchedAudioLfmLayer* first_attn = nullptr;
    for (const auto& ly : out.layers) {
        if (ly.is_shortconv) {
            has_sc = true;
            if (!ly.state_in_conv || !ly.state_out_conv) return false;
        } else {
            has_attn = true;
            if (!ly.positions || !ly.kq_mask || ly.kv_prefix == 0 ||
                !ly.state_in_k || !ly.state_in_v || !ly.state_out_k || !ly.state_out_v) {
                return false;
            }
            if (!out.positions) out.positions = ly.positions;
            else if (out.positions != ly.positions) return false;
            if (!out.kq_mask) out.kq_mask = ly.kq_mask;
            else if (out.kq_mask != ly.kq_mask) return false;
            if (!first_attn) {
                first_attn = &ly;
            } else if (!lfm_rope_specs_equal(ly.rope, first_attn->rope) ||
                       ly.head_dim != first_attn->head_dim ||
                       ly.kv_prefix != first_attn->kv_prefix) {
                return false;
            }
        }
    }
    if (!has_sc || !has_attn) return false;

    // Prologue: REPEAT(in_proj(quant_out(GET_ROWS(quant_cb, inp_codes)) + b) + b)
    // Verify exact per-axis REPEAT semantics: source must be [H, 1, n_frames, 1] and
    // target [H, n_fs, n_frames, 1] so each frame repeats contiguously (AABB, not ABAB).
    const ggml_tensor* rep = ac_strip_reshape_cont(cur);
    if (!rep || rep->op != GGML_OP_REPEAT || !rep->src[0]) return false;
    if (!ggml_is_contiguous(rep) || !ggml_is_contiguous(rep->src[0]) ||
        rep->ne[0] != out.H || rep->ne[3] != 1) {
        return false;
    }
    out.n_fs = static_cast<uint32_t>(rep->ne[1]);
    out.n_frames = static_cast<uint32_t>(rep->ne[2]);
    if (out.n_fs == 0 || out.n_frames == 0 || out.n_fs * out.n_frames != out.S) return false;
    if (rep->src[0]->ne[0] != out.H || rep->src[0]->ne[1] != 1 ||
        rep->src[0]->ne[2] != out.n_frames || rep->src[0]->ne[3] != 1) {
        return false;
    }

    const ggml_tensor* ip_in = nullptr;
    if (!ac_match_linear(rep->src[0], ip_in, out.in_proj_w, out.in_proj_b) || !out.in_proj_b) return false;
    const ggml_tensor* qo_in = nullptr;
    if (!ac_match_linear(ip_in, qo_in, out.quant_out_w, out.quant_out_b) || !out.quant_out_b) return false;
    const ggml_tensor* gr = ac_strip_reshape_cont(qo_in);
    if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[0] || !gr->src[1]) return false;
    if (!ac_is_leaf(gr->src[0]) || !ac_is_leaf(gr->src[1]) || gr->src[1]->type != GGML_TYPE_I32) return false;
    out.quant_cb_w = gr->src[0];
    out.inp_codes = gr->src[1];
    out.n_lvl = static_cast<uint32_t>(out.quant_cb_w->ne[0]);
    if (out.n_lvl == 0 || (static_cast<uint32_t>(out.quant_out_w->ne[0]) % out.n_lvl) != 0) return false;
    out.n_cb = static_cast<uint32_t>(out.quant_out_w->ne[0]) / out.n_lvl;
    if (out.n_cb == 0 || static_cast<uint32_t>(out.inp_codes->ne[0]) != out.n_cb * out.n_frames) return false;

    lfm_find_pos_state(cg, n_nodes, out.S, out.state_in_pos, out.state_out_pos);

    // Verify 100% of cgraph nodes and explicit OUTPUT tensors are covered.
    std::vector<const ggml_tensor*> cov_outs = {out.out_feats};
    if (out.state_out_pos) cov_outs.push_back(out.state_out_pos);
    std::vector<const ggml_tensor*> exp_leaves = {
        out.inp_codes, out.quant_cb_w, out.quant_out_w, out.quant_out_b,
        out.in_proj_w, out.in_proj_b, out.state_in_pos, out.positions, out.kq_mask,
        out.out_norm_w, out.out_proj_w, out.out_proj_b,
    };
    for (const auto& ly : out.layers) {
        exp_leaves.push_back(ly.ln1_w);
        exp_leaves.push_back(ly.attn_post_w);
        exp_leaves.push_back(ly.ln2_w);
        exp_leaves.push_back(ly.ffn_gate_w);
        exp_leaves.push_back(ly.ffn_up_w);
        exp_leaves.push_back(ly.ffn_down_w);
        exp_leaves.push_back(ly.ffn_post_w);
        if (ly.is_shortconv) {
            cov_outs.push_back(ly.state_out_conv);
            exp_leaves.push_back(ly.conv_pw1_w);
            exp_leaves.push_back(ly.conv_dw_w);
            exp_leaves.push_back(ly.conv_pw2_w);
            exp_leaves.push_back(ly.state_in_conv);
        } else {
            cov_outs.push_back(ly.state_out_k);
            cov_outs.push_back(ly.state_out_v);
            exp_leaves.push_back(ly.q_w);
            exp_leaves.push_back(ly.k_w);
            exp_leaves.push_back(ly.v_w);
            exp_leaves.push_back(ly.o_w);
            exp_leaves.push_back(ly.q_norm_w);
            exp_leaves.push_back(ly.k_norm_w);
            exp_leaves.push_back(ly.attn_gate_w);
            exp_leaves.push_back(ly.state_in_k);
            exp_leaves.push_back(ly.state_in_v);
        }
    }
    if (!lfm_verify_full_graph_coverage(cg, cov_outs, exp_leaves)) return false;

    // Complete slab descriptor covering FSQ tables, projections, norms, all layer weights,
    // buffer lifecycles/epochs, and structural parameters.
    AudioLfmSlabDesc desc;
    desc.kind = 3u;
    desc.params = {
        out.layers.size(), out.H, out.out_dim, out.n_cb, out.n_lvl, out.n_fs,
        lfm_f32_bits(out.out_norm_eps),
    };
    bool ok = true;
    ok = ok && lfm_add_tensor_key(desc, out.quant_cb_w);
    ok = ok && lfm_add_tensor_key(desc, out.quant_out_w);
    ok = ok && lfm_add_tensor_key(desc, out.quant_out_b);
    ok = ok && lfm_add_tensor_key(desc, out.in_proj_w);
    ok = ok && lfm_add_tensor_key(desc, out.in_proj_b);
    ok = ok && lfm_add_tensor_key(desc, out.out_norm_w);
    ok = ok && lfm_add_tensor_key(desc, out.out_proj_w);
    ok = ok && lfm_add_tensor_key(desc, out.out_proj_b);
    for (const auto& ly : out.layers) {
        lfm_append_layer_desc(desc, ly, ok);
    }
    if (!ok) return false;
    out.slab_hash = lfm_hash_slab_desc(desc);
    out.slab_desc = std::move(desc);
    return true;
}

bool try_execute_audio_streaming_lfm_codec(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    MatchedStreamingLfmCodec g;
    if (!match_streaming_lfm_codec(cgraph, g)) return false;

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;
    const uint32_t nc = rt->num_cores();
    if ((g.H % (nc * 16u)) != 0) return false;
    for (const auto& ly : g.layers) {
        if ((ly.ffn_size % (nc * 16u)) != 0) return false;
    }

    ggml_backend_buffer_t w_ggml_buf = g.out_norm_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return false;

    auto& cs = get_conformer_state(ctx);
    std::lock_guard<std::mutex> cache_lk(cs.audio_lfm_mu);
    const uint64_t slab_key = g.slab_hash;
    const bool mmap = ctx.opt_mmap_ion;

    constexpr uint8_t kTagAct = 4u;
    constexpr uint8_t kTagDyn = 10u;
    constexpr uint8_t kTagState = 14u;
    constexpr uint8_t kTagPadW = 16u;
    constexpr uint8_t kTagAux = 19u;

    auto sit = cs.audio_lfm_slabs.find(slab_key);
    if (sit != cs.audio_lfm_slabs.end() && !(sit->second.desc == g.slab_desc)) {
        lfm_evict_slab_locked(cs, slab_key);
        sit = cs.audio_lfm_slabs.end();
    }
    if (sit == cs.audio_lfm_slabs.end()) {
        AudioLfmModelSlab slab;
        slab.desc = g.slab_desc;
        slab.slab_id = cs.next_audio_lfm_slab_id++;
        slab.H = g.H;
        slab.out_dim = g.out_dim;
        slab.out_dim_pad = align_up_u32(g.out_dim, 64u);

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 7u + 2u);
        for (const auto& ly : g.layers) {
            if (ly.is_shortconv) {
                wreqs.push_back({ly.conv_pw1_w, 0u});
                wreqs.push_back({ly.conv_pw2_w, 0u});
            } else {
                wreqs.push_back({ly.q_w, 0u});
                wreqs.push_back({ly.k_w, 0u});
                wreqs.push_back({ly.v_w, 0u});
                wreqs.push_back({ly.o_w, 0u});
                if (ly.attn_gate_w && (ly.attn_gate_w->ne[1] % 64) == 0) {
                    wreqs.push_back({ly.attn_gate_w, 0u});
                }
            }
            wreqs.push_back({ly.ffn_gate_w, 0u});
            wreqs.push_back({ly.ffn_up_w, 0u});
            wreqs.push_back({ly.ffn_down_w, 0u});
        }
        if ((g.out_dim % 64u) == 0) {
            wreqs.push_back({g.out_proj_w, 0u});
        }
        for (const auto& wr : wreqs) {
            if (!wr.first || wr.first->buffer != w_ggml_buf) return false;
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, slab_key, slab.wslab)) return false;

        std::vector<uint8_t> aux_buf;
        uint64_t aux_cur = 0;
        auto stage_raw = [&](const void* data, size_t nbytes) -> uint64_t {
            aux_cur = align_up_sz(static_cast<size_t>(aux_cur), 256u);
            const uint64_t off = aux_cur;
            aux_buf.resize(static_cast<size_t>(off + nbytes), 0u);
            if (data && nbytes > 0) std::memcpy(aux_buf.data() + off, data, nbytes);
            aux_cur += nbytes;
            return off;
        };
        auto stage_f32 = [&](const ggml_tensor* t, uint32_t pad_to = 0u) -> uint64_t {
            if (!t) return 0ULL;
            auto v = fetch_tensor_as_f32_flat(t);
            if (pad_to > v.size()) v.resize(pad_to, 0.0f);
            return stage_raw(v.data(), v.size() * sizeof(float));
        };

        std::vector<uint8_t> pad_buf;
        uint64_t pad_cur = 0;

        slab.off_post_ln_w = stage_f32(g.out_norm_w);
        slab.off_out_proj_b = stage_f32(g.out_proj_b, slab.out_dim_pad);
        if ((g.out_dim % 64u) != 0) {
            if (!lfm_stage_padded_weight_slice(wbuf, g.out_proj_w, 0u, slab.out_dim_pad, kTagPadW,
                                               pad_buf, pad_cur, slab.out_proj_mat)) {
                return false;
            }
            slab.has_padded_out_proj = true;
        }

        slab.layer_offs.resize(g.layers.size());
        bool rope_built = false;
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto& lo = slab.layer_offs[il];
            lo.ln1_w = stage_f32(ly.ln1_w);
            lo.attn_post_w = stage_f32(ly.attn_post_w);
            lo.ln2_w = stage_f32(ly.ln2_w);
            lo.ffn_post_w = stage_f32(ly.ffn_post_w);
            if (ly.is_shortconv) {
                auto dw_raw = fetch_tensor_as_f32_flat(ly.conv_dw_w);
                auto dw_tm = pack_dw_conv1d_weight_kc_to_time_major(dw_raw.data(), ly.conv_kernel, g.H);
                lo.conv_dw_w = stage_raw(dw_tm.data(), dw_tm.size() * sizeof(float));
            } else {
                lo.q_nw = stage_f32(ly.q_norm_w);
                lo.k_nw = stage_f32(ly.k_norm_w);
                if (ly.attn_gate_w && (ly.attn_gate_w->ne[1] % 64) != 0) {
                    const uint32_t g_pad = align_up_u32(static_cast<uint32_t>(ly.attn_gate_w->ne[1]), 64u);
                    if (!lfm_stage_padded_weight_slice(wbuf, ly.attn_gate_w, 0u, g_pad, kTagPadW,
                                                       pad_buf, pad_cur, lo.attn_gate_mat)) {
                        return false;
                    }
                    lo.has_padded_gate = true;
                }
                if (!rope_built) {
                    build_rope_freq_table(ly.rope, nullptr, ly.head_dim, slab.rope_table);
                    slab.kv_prefix = ly.kv_prefix;
                    rope_built = true;
                }
            }
        }

        // Cache tiny FSQ prologue weights on host (< 10 us per call!)
        slab.host_quant_cb = fetch_tensor_as_f32_flat(g.quant_cb_w);
        slab.host_quant_out_w = fetch_tensor_as_f32_flat(g.quant_out_w);
        slab.host_quant_out_b = fetch_tensor_as_f32_flat(g.quant_out_b);
        slab.host_in_proj_w = fetch_tensor_as_f32_flat(g.in_proj_w);
        slab.host_in_proj_b = fetch_tensor_as_f32_flat(g.in_proj_b);

        aux_buf.resize(align_up_sz(std::max<size_t>(aux_buf.size(), 4096u), 4096u), 0u);
        slab.aux_ion = rt->alloc_ion(aux_buf.size());
        slab.aux_ion.upload(aux_buf.data(), aux_buf.size(), 0);

        pad_buf.resize(align_up_sz(std::max<size_t>(pad_buf.size(), 4096u), 4096u), 0u);
        slab.pad_w_ion = rt->alloc_ion(pad_buf.size());
        slab.pad_w_ion.upload(pad_buf.data(), pad_buf.size(), 0);
        slab.ion_bytes = lfm_slab_ion_bytes(slab);

        sit = cs.audio_lfm_slabs.emplace(slab_key, std::move(slab)).first;
        cs.audio_lfm_slab_lru.push_back(slab_key);
        lfm_enforce_cache_budget_locked(cs, slab_key);
    }
    const auto& slab = sit->second;

    // 2. Build/reuse compiled 1-Launch program for (slab_key, slab_id, S, nc, core_start)
    uint64_t pkey = mix_hash(slab_key, 0xC0DEC1F3ULL);
    pkey = mix_hash(pkey, slab.slab_id);
    pkey = mix_hash(pkey, g.S);
    pkey = mix_hash(pkey, (static_cast<uint64_t>(nc) << 8) | rt->core_start());
    auto pit = cs.audio_lfm_progs.find(pkey);
    if (pit == cs.audio_lfm_progs.end()) {
        if (cs.audio_lfm_progs.size() >= ConformerBackendState::kMaxAudioLfmProgs &&
            !cs.audio_lfm_prog_lru.empty()) {
            cs.audio_lfm_progs.erase(cs.audio_lfm_prog_lru.front());
            cs.audio_lfm_prog_lru.pop_front();
        }
        AudioLfmProg prog;
        prog.owner_slab_key = slab_key;
        prog.owner_slab_id = slab.slab_id;
        prog.S = g.S;
        prog.num_cores = nc;
        prog.core_start = rt->core_start();

        uint32_t max_ffn = 0, max_q_dim = 0, max_kv_dim = 0, max_d = 0, max_gate_dim = 64u;
        for (const auto& ly : g.layers) {
            max_ffn = std::max(max_ffn, ly.ffn_size);
            if (!ly.is_shortconv) {
                max_q_dim = std::max(max_q_dim, ly.n_heads * ly.head_dim);
                max_kv_dim = std::max(max_kv_dim, ly.n_kv_heads * ly.head_dim);
                max_d = std::max(max_d, ly.head_dim);
                if (ly.attn_gate_w) max_gate_dim = std::max(max_gate_dim, align_up_u32(ly.n_heads, 64u));
            }
        }
        uint32_t kv_bucket = 0, b_kv = 0;
        plan_bidir_attention_scratch(slab.kv_prefix + g.S, max_d, kv_bucket, b_kv);
        prog.kv_bucket = kv_bucket;

        uint64_t acur = 0;
        auto alloc_a = [&](uint64_t b) {
            const uint64_t o = acur;
            acur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(b, 4096ULL)), 4096u);
            return o;
        };
        const uint64_t off_hidden = alloc_a(static_cast<uint64_t>(g.S) * g.H * 2ULL);
        const uint64_t off_norm = alloc_a(static_cast<uint64_t>(g.S) * g.H * 2ULL);
        const uint64_t off_bcx = alloc_a(static_cast<uint64_t>(g.S) * 3u * g.H * 2ULL);
        const uint64_t off_q = alloc_a(static_cast<uint64_t>(g.S) * max_q_dim * 2ULL);
        const uint64_t off_k = alloc_a(static_cast<uint64_t>(g.S) * max_kv_dim * 2ULL);
        const uint64_t off_v = alloc_a(static_cast<uint64_t>(g.S) * max_kv_dim * 2ULL);
        const uint64_t off_gate = alloc_a(static_cast<uint64_t>(g.S) * max_gate_dim * 2ULL);
        const uint64_t off_k_scr = alloc_a(static_cast<uint64_t>(kv_bucket) * max_kv_dim * 2ULL);
        const uint64_t off_v_scr = alloc_a(static_cast<uint64_t>(kv_bucket) * max_kv_dim * 2ULL);
        const uint64_t off_attn_out = alloc_a(static_cast<uint64_t>(g.S) * std::max(max_q_dim, g.H) * 2ULL);
        const uint64_t off_proj_tmp = alloc_a(static_cast<uint64_t>(g.S) * g.H * 2ULL);
        const uint64_t off_ffn_gate = alloc_a(static_cast<uint64_t>(g.S) * max_ffn * 2ULL);
        const uint64_t off_ffn_up = alloc_a(static_cast<uint64_t>(g.S) * max_ffn * 2ULL);
        const uint64_t off_out = alloc_a(static_cast<uint64_t>(g.S) * slab.out_dim_pad * 2ULL);

        prog.off_in = off_hidden;
        prog.off_out = off_out;
        prog.act_ion = rt->alloc_ion(static_cast<size_t>(acur));
        if (mmap) prog.act_ion.map();

        uint64_t scur = 0;
        auto alloc_s = [&](uint64_t b) {
            const uint64_t o = scur;
            scur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(b, 256ULL)), 256u);
            return o;
        };
        prog.conv_state_offs.assign(g.layers.size(), 0ULL);
        prog.k_state_offs.assign(g.layers.size(), 0ULL);
        prog.v_state_offs.assign(g.layers.size(), 0ULL);
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            if (ly.is_shortconv) {
                prog.conv_state_offs[il] = alloc_s(static_cast<uint64_t>(ly.conv_kernel - 1u) * g.H * sizeof(float));
            } else {
                const uint64_t kv_b = static_cast<uint64_t>(ly.kv_prefix) * ly.n_kv_heads * ly.head_dim * 2ULL;
                prog.k_state_offs[il] = alloc_s(kv_b);
                prog.v_state_offs[il] = alloc_s(kv_b);
            }
        }
        prog.state_ion = rt->alloc_ion(static_cast<size_t>(align_up_sz(std::max<uint64_t>(scur, 4096ULL), 4096u)));
        if (mmap) prog.state_ion.map();

        uint64_t dcur = 0;
        prog.off_rope_cos = dcur;
        dcur += align_up_sz(static_cast<size_t>(g.S) * (max_d / 2u) * sizeof(float), 4096u);
        prog.off_rope_sin = dcur;
        dcur += align_up_sz(static_cast<size_t>(g.S) * (max_d / 2u) * sizeof(float), 4096u);
        prog.off_mask = dcur;
        dcur += align_up_sz(static_cast<size_t>(g.S) * kv_bucket * sizeof(float), 4096u);
        prog.dyn_ion = rt->alloc_ion(static_cast<size_t>(std::max<uint64_t>(dcur, 4096ULL)));
        if (mmap) prog.dyn_ion.map();

        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x28u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());

        lfm_emit_layers(*rt, mmap, cmd, prog.progs, g.layers, slab, wbuf,
                        g.S, g.H, kv_bucket,
                        kTagAct, kTagAux, kTagState, kTagDyn,
                        off_hidden, off_norm, off_bcx,
                        off_q, off_k, off_v, off_gate, off_k_scr, off_v_scr,
                        off_attn_out, off_proj_tmp, off_ffn_gate, off_ffn_up,
                        prog.off_rope_cos, prog.off_rope_sin, prog.off_mask,
                        prog.conv_state_offs, prog.k_state_offs, prog.v_state_offs,
                        take_msg);

        // Final RMSNorm + output polar STFT projection
        {
            RmsNormConfig rn;
            rn.M = g.S; rn.hidden = g.H; rn.eps = g.out_norm_eps; rn.has_weight = true;
            rn.tag_input = kTagAct; rn.offset_input = off_hidden;
            rn.tag_weight = kTagAux; rn.offset_weight = slab.off_post_ln_w;
            rn.tag_output = kTagAct; rn.offset_output = off_norm;
            rn.emit_end_barrier = true; rn.barrier_msg_id = take_msg();
            emit_rmsnorm_4core(cmd, rn);
        }
        const WhisperPackedMat& om = slab.has_padded_out_proj
                                         ? slab.out_proj_mat
                                         : find_whisper_mat(slab.wslab, wbuf, g.out_proj_w);
        lfm_emit_linear(cmd, g.S, off_norm, off_out, om,
                        kTagAct, kTagAux, slab.off_out_proj_b, true, take_msg);

        cmd.finalize();
        prog.progs.push_back(detail::StaticProgram::upload(*rt, cmd, mmap));
        prog.ion_bytes = lfm_prog_ion_bytes(prog);
        pit = cs.audio_lfm_progs.emplace(pkey, std::move(prog)).first;
        cs.audio_lfm_prog_lru.push_back(pkey);
        lfm_enforce_cache_budget_locked(cs, slab_key);
    }
    auto& prog = pit->second;

    // 3. Tiny FSQ prologue on host: get_rows(quant_cb) -> quant_out -> in_proj -> repeat(n_fs)
    {
        auto codes = fetch_tensor_i64_flat(g.inp_codes);
        if (codes.size() < static_cast<size_t>(g.n_cb) * g.n_frames) return false;
        const uint32_t q_in_d = g.n_cb * g.n_lvl;
        const uint32_t q_mid_d = static_cast<uint32_t>(g.quant_out_w->ne[1]);
        const uint32_t cb_rows = static_cast<uint32_t>(g.quant_cb_w->ne[1]);
        std::vector<float> q_vec(q_in_d, 0.0f);
        std::vector<float> mid(q_mid_d, 0.0f);
        std::vector<float> h_row(g.H, 0.0f);
        std::vector<uint16_t> inp_bf16(static_cast<size_t>(g.S) * g.H, 0u);
        for (uint32_t f = 0; f < g.n_frames; ++f) {
            for (uint32_t cb = 0; cb < g.n_cb; ++cb) {
                const int64_t c = codes[static_cast<size_t>(f) * g.n_cb + cb];
                if (c < 0 || c >= static_cast<int64_t>(cb_rows)) return false;
                std::memcpy(q_vec.data() + static_cast<size_t>(cb) * g.n_lvl,
                            slab.host_quant_cb.data() + static_cast<size_t>(c) * g.n_lvl,
                            g.n_lvl * sizeof(float));
            }
            for (uint32_t o = 0; o < q_mid_d; ++o) {
                const float* w = slab.host_quant_out_w.data() + static_cast<size_t>(o) * q_in_d;
                float acc = slab.host_quant_out_b[o];
                for (uint32_t k = 0; k < q_in_d; ++k) acc += q_vec[k] * w[k];
                mid[o] = acc;
            }
            for (uint32_t o = 0; o < g.H; ++o) {
                const float* w = slab.host_in_proj_w.data() + static_cast<size_t>(o) * q_mid_d;
                float acc = slab.host_in_proj_b[o];
                for (uint32_t k = 0; k < q_mid_d; ++k) acc += mid[k] * w[k];
                h_row[o] = acc;
            }
            uint16_t* dst0 = inp_bf16.data() + static_cast<size_t>(f * g.n_fs) * g.H;
            f32_to_bf16_vec(h_row.data(), dst0, g.H);
            for (uint32_t r = 1; r < g.n_fs; ++r) {
                std::memcpy(dst0 + static_cast<size_t>(r) * g.H, dst0, g.H * sizeof(uint16_t));
            }
        }
        upload_bf16_slice(prog.act_ion, prog.off_in, inp_bf16.data(), inp_bf16.size(), mmap);
    }

    // Upload layer states + RoPE + mask
    for (size_t il = 0; il < g.layers.size(); ++il) {
        const auto& ly = g.layers[il];
        if (ly.is_shortconv) {
            const uint32_t d_conv = ly.conv_kernel - 1u;
            auto st_f32 = fetch_tensor_as_f32_flat(ly.state_in_conv);
            std::vector<float> tm(static_cast<size_t>(d_conv) * g.H, 0.0f);
            for (uint32_t ch = 0; ch < g.H; ++ch) {
                for (uint32_t k = 0; k < d_conv; ++k) {
                    tm[static_cast<size_t>(k) * g.H + ch] = st_f32[static_cast<size_t>(ch) * d_conv + k];
                }
            }
            const size_t bytes = tm.size() * sizeof(float);
            uint8_t* m = mmap ? static_cast<uint8_t*>(prog.state_ion.map()) : nullptr;
            if (m) {
                std::memcpy(m + prog.conv_state_offs[il], tm.data(), bytes);
                prog.state_ion.flush(static_cast<size_t>(prog.conv_state_offs[il]), bytes);
            } else {
                prog.state_ion.upload(tm.data(), bytes, static_cast<size_t>(prog.conv_state_offs[il]));
            }
        } else {
            auto k_in = fetch_tensor_as_f32_flat(ly.state_in_k);
            auto v_in = fetch_tensor_as_f32_flat(ly.state_in_v);
            upload_f32_as_bf16_slice(prog.state_ion, prog.k_state_offs[il], k_in.data(), k_in.size(), mmap);
            upload_f32_as_bf16_slice(prog.state_ion, prog.v_state_offs[il], v_in.data(), v_in.size(), mmap);
        }
    }
    {
        auto pos_i64 = fetch_tensor_i64_flat(g.positions);
        std::vector<int32_t> pos32(g.S, 0);
        for (uint32_t t = 0; t < g.S && t < pos_i64.size(); ++t) pos32[t] = static_cast<int32_t>(pos_i64[t]);
        const uint32_t half_d = slab.rope_table.out_pairs;
        std::vector<float> cos_b(static_cast<size_t>(g.S) * half_d);
        std::vector<float> sin_b(static_cast<size_t>(g.S) * half_d);
        compute_ggml_rope_cos_sin_fast(slab.rope_table, pos32.data(), g.S, cos_b.data(), sin_b.data());

        auto mask_raw = fetch_tensor_as_f32_flat(g.kq_mask);
        const uint32_t m_cols = static_cast<uint32_t>(g.kq_mask->ne[0]);
        std::vector<float> mask_pad(static_cast<size_t>(g.S) * prog.kv_bucket, -1e9f);
        const uint32_t copy_c = std::min(m_cols, prog.kv_bucket);
        for (uint32_t q = 0; q < g.S; ++q) {
            for (uint32_t c = 0; c < copy_c; ++c) {
                const float v = mask_raw[static_cast<size_t>(q) * m_cols + c];
                mask_pad[static_cast<size_t>(q) * prog.kv_bucket + c] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
            }
        }
        auto upload_f32_dyn = [&](uint64_t off, const std::vector<float>& v) {
            const size_t bytes = v.size() * sizeof(float);
            uint8_t* m = mmap ? static_cast<uint8_t*>(prog.dyn_ion.map()) : nullptr;
            if (m) {
                std::memcpy(m + off, v.data(), bytes);
                prog.dyn_ion.flush(static_cast<size_t>(off), bytes);
            } else {
                prog.dyn_ion.upload(v.data(), bytes, static_cast<size_t>(off));
            }
        };
        upload_f32_dyn(prog.off_rope_cos, cos_b);
        upload_f32_dyn(prog.off_rope_sin, sin_b);
        upload_f32_dyn(prog.off_mask, mask_pad);
    }

    // 4. Launch single NPU program
    MultiFullnetRequest& req = ctx.launch_req;
    for (const auto& sp : prog.progs) {
        req.reset_keep_capacity();
        req.inputs.push_back({prog.act_ion.device_addr(), make_tagged_addr(kTagAct, 0), 0});
        req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({prog.dyn_ion.device_addr(), make_tagged_addr(kTagDyn, 0), 0});
        if (slab.wslab.ion.valid()) {
            req.inputs.push_back({slab.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
        }
        req.inputs.push_back({prog.state_ion.device_addr(), make_tagged_addr(kTagState, 0), 0});
        req.inputs.push_back({slab.pad_w_ion.device_addr(), make_tagged_addr(kTagPadW, 0), 0});
        req.inputs.push_back({slab.aux_ion.device_addr(), make_tagged_addr(kTagAux, 0), 0});
        sp.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }

    // 5. Read back polar STFT frames [S, out_dim] + all streaming state_out tensors
    {
        std::vector<float> out_pad(static_cast<size_t>(g.S) * slab.out_dim_pad);
        download_bf16_as_f32_slice(prog.act_ion, prog.off_out, out_pad.data(), out_pad.size(), mmap);
        std::vector<float> out_f32(static_cast<size_t>(g.S) * g.out_dim);
        for (uint32_t t = 0; t < g.S; ++t) {
            std::memcpy(out_f32.data() + static_cast<size_t>(t) * g.out_dim,
                        out_pad.data() + static_cast<size_t>(t) * slab.out_dim_pad,
                        g.out_dim * sizeof(float));
        }
        store_f32_to_tensor(g.out_feats, out_f32);

        if (g.state_in_pos && g.state_out_pos) {
            auto p = fetch_tensor_as_f32_flat(g.state_in_pos);
            if (!p.empty()) {
                p[0] += static_cast<float>(g.S);
                store_f32_to_tensor(g.state_out_pos, p);
            }
        }
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            if (ly.is_shortconv) {
                const uint32_t d_conv = ly.conv_kernel - 1u;
                std::vector<float> tm(static_cast<size_t>(d_conv) * g.H);
                const size_t bytes = tm.size() * sizeof(float);
                const uint8_t* m = mmap ? static_cast<const uint8_t*>(prog.state_ion.map()) : nullptr;
                if (m) {
                    prog.state_ion.invalidate(static_cast<size_t>(prog.conv_state_offs[il]), bytes);
                    std::memcpy(tm.data(), m + prog.conv_state_offs[il], bytes);
                } else {
                    prog.state_ion.download(tm.data(), bytes, static_cast<size_t>(prog.conv_state_offs[il]));
                }
                std::vector<float> ch_major(tm.size());
                for (uint32_t ch = 0; ch < g.H; ++ch) {
                    for (uint32_t k = 0; k < d_conv; ++k) {
                        ch_major[static_cast<size_t>(ch) * d_conv + k] = tm[static_cast<size_t>(k) * g.H + ch];
                    }
                }
                store_f32_to_tensor(ly.state_out_conv, ch_major);
            } else {
                const size_t kv_elems = static_cast<size_t>(ly.kv_prefix) * ly.n_kv_heads * ly.head_dim;
                std::vector<float> ko(kv_elems), vo(kv_elems);
                download_bf16_as_f32_slice(prog.state_ion, prog.k_state_offs[il], ko.data(), kv_elems, mmap);
                download_bf16_as_f32_slice(prog.state_ion, prog.v_state_offs[il], vo.data(), kv_elems, mmap);
                store_f32_to_tensor(ly.state_out_k, ko);
                store_f32_to_tensor(ly.state_out_v, vo);
            }
        }
    }

    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ============================================================================
// Cache-Aware Causal-Stem RelPos FastConformer + Prompt Adapter (Offline & Streaming)
// & 1-Launch RNN-T Predictor / Joint Decoders (Pure Topology, 0 Model Hardcoding)
// ============================================================================

struct CaStemStage {
    bool is_dw = false;
    bool is_pw1x1 = false;
    bool has_relu = false;
    bool has_zero_time_prefix = false;
    uint32_t in_h = 0, in_w = 0, in_c = 0;
    uint32_t out_h = 0, out_w = 0, out_c = 0;
    uint32_t kh = 0, kw = 0, sh = 1, sw = 1, dh = 1, dw = 1;
    uint32_t pad_top = 0, pad_bottom = 0, pad_left = 0, pad_right = 0;
    const ggml_tensor* weight = nullptr;
    const ggml_tensor* bias = nullptr;
    const ggml_tensor* time_mask = nullptr;
    const ggml_tensor* sub_cache_in = nullptr;
    const ggml_tensor* sub_cache_out = nullptr;
    const ggml_tensor* pad_freq_node = nullptr;
};

struct CaFfnBlock {
    const ggml_tensor* norm_w = nullptr;
    const ggml_tensor* norm_b = nullptr;
    float norm_eps = 1e-5f;
    const ggml_tensor* fc1_w = nullptr;
    const ggml_tensor* fc1_b = nullptr;
    const ggml_tensor* fc2_w = nullptr;
    const ggml_tensor* fc2_b = nullptr;
    uint32_t ffn_size = 0;
    float res_scale = 0.5f;
};

struct CaConfLayer {
    CaFfnBlock ffn1;
    const ggml_tensor* attn_norm_w = nullptr;
    const ggml_tensor* attn_norm_b = nullptr;
    float attn_norm_eps = 1e-5f;
    const ggml_tensor* q_w = nullptr;
    const ggml_tensor* q_b = nullptr;
    const ggml_tensor* k_w = nullptr;
    const ggml_tensor* k_b = nullptr;
    const ggml_tensor* v_w = nullptr;
    const ggml_tensor* v_b = nullptr;
    const ggml_tensor* o_w = nullptr;
    const ggml_tensor* o_b = nullptr;
    const ggml_tensor* pos_bias_u = nullptr;
    const ggml_tensor* pos_bias_v = nullptr;
    const ggml_tensor* projected_pos_emb = nullptr;
    const ggml_tensor* k_cache_in = nullptr;
    const ggml_tensor* v_cache_in = nullptr;
    const ggml_tensor* k_cache_out = nullptr;
    const ggml_tensor* v_cache_out = nullptr;
    float attn_scale = 0.0f;

    const ggml_tensor* conv_norm_w = nullptr;
    const ggml_tensor* conv_norm_b = nullptr;
    float conv_norm_eps = 1e-5f;
    const ggml_tensor* conv_pw1_w = nullptr;
    const ggml_tensor* conv_pw1_b = nullptr;
    const ggml_tensor* conv_dw_w = nullptr;
    const ggml_tensor* conv_dw_b = nullptr;
    const ggml_tensor* conv_post_ln_w = nullptr;
    const ggml_tensor* conv_post_ln_b = nullptr;
    float conv_post_ln_eps = 1e-5f;
    const ggml_tensor* conv_pw2_w = nullptr;
    const ggml_tensor* conv_pw2_b = nullptr;
    const ggml_tensor* conv_cache_in = nullptr;
    const ggml_tensor* conv_cache_out = nullptr;
    uint32_t conv_kernel = 9;
    uint32_t conv_pad_left = 8;
    uint32_t conv_pad_right = 0;

    CaFfnBlock ffn2;
    const ggml_tensor* out_norm_w = nullptr;
    const ggml_tensor* out_norm_b = nullptr;
    float out_norm_eps = 1e-5f;
};

struct MatchedCacheAwareConfGraph {
    bool is_streaming = false;
    bool first_chunk = false;
    uint32_t in_frames = 0;
    uint32_t in_feat = 0;
    uint32_t S = 0;
    uint32_t S_kv = 0;
    uint32_t S_prefix = 0;
    uint32_t H = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t prompt_dim = 0;
    uint32_t prompt_mid = 0;
    uint32_t out_dim = 0;

    const ggml_tensor* input = nullptr;
    const ggml_tensor* keep_mask = nullptr;
    const ggml_tensor* attn_mask_2d = nullptr;
    const ggml_tensor* prompt = nullptr;
    const ggml_tensor* pre_enc_w = nullptr;
    const ggml_tensor* pre_enc_b = nullptr;
    const ggml_tensor* prompt_l1_w = nullptr;
    const ggml_tensor* prompt_l1_b = nullptr;
    const ggml_tensor* prompt_l2_w = nullptr;
    const ggml_tensor* prompt_l2_b = nullptr;
    const ggml_tensor* out_proj_w = nullptr;
    const ggml_tensor* out_proj_b = nullptr;
    const ggml_tensor* output = nullptr;

    std::vector<CaStemStage> stem_stages;
    std::vector<CaConfLayer> layers;
    uint64_t structural_hash = 0;
};

struct CacheAwareConfPlan {
    uint64_t key = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    uint32_t S = 0;
    uint32_t S_kv = 0;
    uint32_t S_pad = 0;
    bool is_streaming = false;
    WhisperPackedSlab wslab;
    IonBuffer conv_w_ion;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    std::vector<uint64_t> off_stage_masks;
    uint64_t off_keep_mask = 0;
    uint64_t off_attn_mask = 0;
    std::vector<detail::StaticProgram> progs;
    std::vector<ggml_backend_buffer_t> tracked_buffers;
};

struct RnntJointPlan {
    uint64_t key = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t N_pad = 0;
    WhisperPackedSlab wslab;
    IonBuffer aux_ion;
    IonBuffer act_ion;
    uint64_t off_in = 0;
    uint64_t off_out = 0;
    detail::StaticProgram prog;
    std::vector<ggml_backend_buffer_t> tracked_buffers;
};

struct RnntPredJointPlan {
    uint64_t key = 0;
    uint32_t D = 0;
    uint32_t V = 0;
    uint32_t V_pad = 0;
    uint32_t n_layers = 0;
    WhisperPackedSlab wslab;
    IonBuffer aux_ion;
    IonBuffer act_ion;
    uint64_t off_emb = 0;
    uint64_t off_enc = 0;
    std::vector<uint64_t> off_h;
    std::vector<uint64_t> off_c;
    uint64_t off_dec_cache = 0;
    uint64_t off_logits = 0;
    detail::StaticProgram prog;
    std::vector<ggml_backend_buffer_t> tracked_buffers;
};

struct CaExtrasState {
    static constexpr size_t kMaxConfPlans = 8u;
    static constexpr size_t kMaxRnntPlans = 16u;
    std::mutex mu;
    std::unordered_map<uint64_t, CacheAwareConfPlan> conf_plans;
    std::deque<uint64_t> conf_lru;
    std::unordered_map<uint64_t, RnntJointPlan> joint_plans;
    std::deque<uint64_t> joint_lru;
    std::unordered_map<uint64_t, RnntPredJointPlan> pred_plans;
    std::deque<uint64_t> pred_lru;
};

struct CaExtrasRegistry {
    std::mutex mu;
    std::unordered_map<ConformerBackendState*, std::unique_ptr<CaExtrasState>> states;
};

CaExtrasRegistry& ca_extras_registry() {
    static CaExtrasRegistry reg;
    return reg;
}

CaExtrasState& get_ca_extras_state(BackendContext& ctx) {
    ConformerBackendState* cs = &get_conformer_state(ctx);
    auto& reg = ca_extras_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto& ptr = reg.states[cs];
    if (!ptr) ptr = std::make_unique<CaExtrasState>();
    return *ptr;
}

void ca_extras_on_unregister(ConformerBackendState* cs) {
    if (!cs) return;
    auto& reg = ca_extras_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.states.erase(cs);
}

void ca_extras_on_buffer_freed(ggml_backend_buffer_t buffer) {
    if (!buffer) return;
    auto& reg = ca_extras_registry();
    std::lock_guard<std::mutex> rlk(reg.mu);
    for (auto& kv : reg.states) {
        if (!kv.second) continue;
        auto& st = *kv.second;
        std::lock_guard<std::mutex> lk(st.mu);
        auto evict_map = [&](auto& mp, auto& lru) {
            for (auto it = mp.begin(); it != mp.end();) {
                const auto& tb = it->second.tracked_buffers;
                if (std::find(tb.begin(), tb.end(), buffer) != tb.end()) {
                    const uint64_t k = it->first;
                    it = mp.erase(it);
                    lru.erase(std::remove(lru.begin(), lru.end(), k), lru.end());
                } else {
                    ++it;
                }
            }
        };
        evict_map(st.conf_plans, st.conf_lru);
        evict_map(st.joint_plans, st.joint_lru);
        evict_map(st.pred_plans, st.pred_lru);
    }
}

inline int32_t ca_op_i32(const ggml_tensor* t, int idx) {
    int32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const char*>(t->op_params) + static_cast<size_t>(idx) * 4u, sizeof(v));
    return v;
}

inline float ca_op_f32(const ggml_tensor* t, int idx) {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const char*>(t->op_params) + static_cast<size_t>(idx) * 4u, sizeof(v));
    return v;
}

inline bool ca_is_leaf(const ggml_tensor* t) {
    return t != nullptr && t->op == GGML_OP_NONE && t->src[0] == nullptr;
}

inline bool ca_is_weight_like(const ggml_tensor* t) {
    if (!t) return false;
    if (ca_is_leaf(t)) return true;
    if (t->op == GGML_OP_RESHAPE && t->src[0] && ca_is_leaf(t->src[0])) return true;
    return false;
}

const ggml_tensor* ca_strip_reshape(const ggml_tensor* t) {
    while (t && t->op == GGML_OP_RESHAPE && t->src[0]) t = t->src[0];
    return t;
}

const ggml_tensor* ca_strip_views(const ggml_tensor* t, bool strip_cont = true) {
    for (int guard = 0; t && guard < 16; ++guard) {
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            const ggml_tensor* next = t->src[0] ? t->src[0] : t->view_src;
            if (!next) break;
            t = next;
        } else if (strip_cont && t->op == GGML_OP_CONT && t->src[0]) {
            t = t->src[0];
        } else {
            break;
        }
    }
    return t;
}

bool ca_match_unary(const ggml_tensor* t, ggml_unary_op uo, const ggml_tensor*& out_in) {
    t = ca_strip_reshape(t);
    if (!t || t->op != GGML_OP_UNARY || !t->src[0]) return false;
    if (ggml_get_unary_op(t) != uo) return false;
    out_in = t->src[0];
    return true;
}

bool ca_match_linear(const ggml_tensor* t, const ggml_tensor*& out_in,
                     const ggml_tensor*& out_w, const ggml_tensor*& out_b) {
    out_b = nullptr;
    t = ca_strip_reshape(t);
    if (!t) return false;
    if (t->op == GGML_OP_ADD && t->src[0] && t->src[1]) {
        const ggml_tensor* b = ca_strip_views(t->src[1], true);
        if (b && b->op == GGML_OP_REPEAT && b->src[0]) b = ca_strip_views(b->src[0], true);
        const ggml_tensor* mm = ca_strip_reshape(t->src[0]);
        if (ca_is_leaf(b) && mm && mm->op == GGML_OP_MUL_MAT) {
            out_b = b;
            t = mm;
        } else {
            b = ca_strip_views(t->src[0], true);
            if (b && b->op == GGML_OP_REPEAT && b->src[0]) b = ca_strip_views(b->src[0], true);
            mm = ca_strip_reshape(t->src[1]);
            if (ca_is_leaf(b) && mm && mm->op == GGML_OP_MUL_MAT) {
                out_b = b;
                t = mm;
            }
        }
    }
    if (!t || t->op != GGML_OP_MUL_MAT || !t->src[0] || !t->src[1]) return false;
    if (!ca_is_weight_like(t->src[0])) return false;
    out_w = t->src[0];
    out_in = ca_strip_views(t->src[1], true);
    return out_in != nullptr;
}

bool ca_match_layernorm(const ggml_tensor* t, const ggml_tensor*& out_in,
                        const ggml_tensor*& out_w, const ggml_tensor*& out_b, float& out_eps) {
    out_w = nullptr;
    out_b = nullptr;
    out_eps = 1e-5f;
    t = ca_strip_reshape(t);
    if (!t) return false;
    if (t->op == GGML_OP_ADD && t->src[0] && t->src[1]) {
        auto get_leaf = [](const ggml_tensor* x) -> const ggml_tensor* {
            if (x && x->op == GGML_OP_REPEAT && x->src[0]) x = x->src[0];
            x = ca_strip_views(x, true);
            return ca_is_leaf(x) ? x : nullptr;
        };
        if (const ggml_tensor* b = get_leaf(t->src[1])) {
            out_b = b;
            t = ca_strip_reshape(t->src[0]);
        } else if (const ggml_tensor* b0 = get_leaf(t->src[0])) {
            out_b = b0;
            t = ca_strip_reshape(t->src[1]);
        }
    }
    if (t && t->op == GGML_OP_MUL && t->src[0] && t->src[1]) {
        auto get_leaf = [](const ggml_tensor* x) -> const ggml_tensor* {
            if (x && x->op == GGML_OP_REPEAT && x->src[0]) x = x->src[0];
            x = ca_strip_views(x, true);
            return ca_is_leaf(x) ? x : nullptr;
        };
        if (const ggml_tensor* w = get_leaf(t->src[1])) {
            out_w = w;
            t = ca_strip_reshape(t->src[0]);
        } else if (const ggml_tensor* w0 = get_leaf(t->src[0])) {
            out_w = w0;
            t = ca_strip_reshape(t->src[1]);
        }
    }
    if (!t || t->op != GGML_OP_NORM || !t->src[0]) return false;
    out_eps = ca_op_f32(t, 0);
    out_in = ca_strip_reshape(t->src[0]);
    return out_in != nullptr && out_w != nullptr;
}

bool ca_match_mask_mul(const ggml_tensor* t, const ggml_tensor*& out_in, const ggml_tensor*& out_mask) {
    t = ca_strip_reshape(t);
    if (!t || t->op != GGML_OP_MUL || !t->src[0] || !t->src[1]) return false;
    auto extract_i32_mask = [](const ggml_tensor* m) -> const ggml_tensor* {
        if (!m) return nullptr;
        if (m->op == GGML_OP_REPEAT && m->src[0]) m = m->src[0];
        m = ca_strip_views(m, true);
        if (m && m->op == GGML_OP_CPY && m->src[0]) m = m->src[0];
        if (m && m->op == GGML_OP_CONT && m->src[0]) m = m->src[0];
        // ggml_cast lowers to GGML_OP_CPY or GGML_OP_CAST depending on GGML version
        if (m && m->src[0] && m->type == GGML_TYPE_F32 && m->src[0]->type == GGML_TYPE_I32) {
            m = m->src[0];
        }
        return (ca_is_leaf(m) && m->type == GGML_TYPE_I32) ? m : nullptr;
    };
    if (const ggml_tensor* m1 = extract_i32_mask(t->src[1])) {
        out_in = t->src[0];
        out_mask = m1;
        return true;
    }
    if (const ggml_tensor* m0 = extract_i32_mask(t->src[0])) {
        out_in = t->src[1];
        out_mask = m0;
        return true;
    }
    return false;
}

bool ca_match_silu_ffn(const ggml_tensor* br, const ggml_tensor* exp_in, CaFfnBlock& ffn) {
    ffn = CaFfnBlock{};
    const ggml_tensor* cur = ca_strip_reshape(br);
    if (!cur) return false;
    if (cur->op == GGML_OP_SCALE && cur->src[0]) {
        ffn.res_scale = ca_op_f32(cur, 0);
        cur = ca_strip_reshape(cur->src[0]);
    } else {
        ffn.res_scale = 1.0f;
    }
    const ggml_tensor* act_out = nullptr;
    if (!ca_match_linear(cur, act_out, ffn.fc2_w, ffn.fc2_b)) return false;
    const ggml_tensor* fc1_out = nullptr;
    if (!ca_match_unary(act_out, GGML_UNARY_OP_SILU, fc1_out)) return false;
    const ggml_tensor* ln_out = nullptr;
    if (!ca_match_linear(fc1_out, ln_out, ffn.fc1_w, ffn.fc1_b)) return false;
    const ggml_tensor* x_in = nullptr;
    if (!ca_match_layernorm(ln_out, x_in, ffn.norm_w, ffn.norm_b, ffn.norm_eps)) return false;
    ffn.ffn_size = static_cast<uint32_t>(ffn.fc1_w->ne[1]);
    return ca_strip_reshape(x_in) == ca_strip_reshape(exp_in);
}

bool ca_trace_bd_mm(const ggml_tensor* t, uint32_t S, uint32_t S_kv, const ggml_tensor*& out_bd_mm) {
    if (!t) return false;
    const int64_t exp_pos = static_cast<int64_t>(2u * S_kv - 1u);
    const ggml_tensor* u = t;
    for (int step = 0; u && step < 16; ++step) {
        if (u->op == GGML_OP_MUL_MAT && u->ne[0] == exp_pos && u->ne[1] == static_cast<int64_t>(S)) {
            out_bd_mm = u;
            return true;
        }
        if (u->op == GGML_OP_CONCAT && u->src[0] && u->src[1]) {
            const ggml_tensor* s1 = ca_strip_views(u->src[1], true);
            if (s1 && s1->op == GGML_OP_MUL_MAT &&
                s1->ne[0] == exp_pos && s1->ne[1] == static_cast<int64_t>(S)) {
                out_bd_mm = s1;
                return true;
            }
            const ggml_tensor* s0 = ca_strip_views(u->src[0], true);
            if (s0 && s0->op == GGML_OP_MUL_MAT &&
                s0->ne[0] == exp_pos && s0->ne[1] == static_cast<int64_t>(S)) {
                out_bd_mm = s0;
                return true;
            }
            return false;
        }
        if (u->op == GGML_OP_VIEW || u->op == GGML_OP_RESHAPE || u->op == GGML_OP_CONT) {
            u = u->src[0] ? u->src[0] : u->view_src;
        } else {
            break;
        }
    }
    return false;
}

bool ca_is_zero_prefix_node(const ggml_tensor* t) {
    if (!t) return false;
    t = ca_strip_reshape(t);
    return t->op == GGML_OP_SCALE && ca_op_f32(t, 0) == 0.0f;
}

bool ca_match_conv2d(const ggml_tensor* node,
                     const ggml_tensor*& out_w, const ggml_tensor*& out_x,
                     uint32_t& sw, uint32_t& sh, uint32_t& pw, uint32_t& ph,
                     uint32_t& dw, uint32_t& dh) {
    const ggml_tensor* cur = ca_strip_views(node, true);
    if (!cur) return false;
    if (cur->op == GGML_OP_CONV_2D && cur->src[0] && cur->src[1]) {
        const ggml_tensor* w = ca_strip_views(cur->src[0], true);
        if (!ca_is_leaf(w)) return false;
        const int32_t s0 = ca_op_i32(cur, 0), s1 = ca_op_i32(cur, 1);
        const int32_t p0 = ca_op_i32(cur, 2), p1 = ca_op_i32(cur, 3);
        const int32_t d0 = ca_op_i32(cur, 4), d1 = ca_op_i32(cur, 5);
        if (s0 <= 0 || s1 <= 0 || p0 < 0 || p1 < 0 || d0 <= 0 || d1 <= 0) return false;
        out_w = w; out_x = cur->src[1];
        sw = static_cast<uint32_t>(s0); sh = static_cast<uint32_t>(s1);
        pw = static_cast<uint32_t>(p0); ph = static_cast<uint32_t>(p1);
        dw = static_cast<uint32_t>(d0); dh = static_cast<uint32_t>(d1);
        return true;
    }
    if (cur->op == GGML_OP_MUL_MAT && cur->src[0] && cur->src[1]) {
        const ggml_tensor* s0_n = ca_strip_views(cur->src[0], true);
        const ggml_tensor* s1_n = ca_strip_views(cur->src[1], true);
        const ggml_tensor* im2col = nullptr;
        const ggml_tensor* w_cand = nullptr;
        if (s0_n && s0_n->op == GGML_OP_IM2COL && s0_n->src[0] && s0_n->src[1]) {
            im2col = s0_n; w_cand = s1_n;
        } else if (s1_n && s1_n->op == GGML_OP_IM2COL && s1_n->src[0] && s1_n->src[1]) {
            im2col = s1_n; w_cand = s0_n;
        }
        if (im2col && w_cand) {
            const ggml_tensor* w = ca_strip_views(im2col->src[0], true);
            if (!ca_is_leaf(w) || w != w_cand) return false;
            const int32_t s0 = ca_op_i32(im2col, 0), s1 = ca_op_i32(im2col, 1);
            const int32_t p0 = ca_op_i32(im2col, 2), p1 = ca_op_i32(im2col, 3);
            const int32_t d0 = ca_op_i32(im2col, 4), d1 = ca_op_i32(im2col, 5);
            if (s0 <= 0 || s1 <= 0 || p0 < 0 || p1 < 0 || d0 <= 0 || d1 <= 0) return false;
            out_w = w; out_x = im2col->src[1];
            sw = static_cast<uint32_t>(s0); sh = static_cast<uint32_t>(s1);
            pw = static_cast<uint32_t>(p0); ph = static_cast<uint32_t>(p1);
            dw = static_cast<uint32_t>(d0); dh = static_cast<uint32_t>(d1);
            return true;
        }
    }
    return false;
}

bool ca_node_reaches(const ggml_tensor* root, const ggml_tensor* target, int max_depth = 8) {
    if (!root || !target) return false;
    if (root == target) return true;
    if (max_depth <= 0) return false;
    if (root->op == GGML_OP_CONT || root->op == GGML_OP_VIEW ||
        root->op == GGML_OP_RESHAPE || root->op == GGML_OP_PERMUTE ||
        root->op == GGML_OP_TRANSPOSE) {
        const ggml_tensor* s = root->src[0] ? root->src[0] : root->view_src;
        return ca_node_reaches(s, target, max_depth - 1);
    }
    if (root->op == GGML_OP_CONCAT) {
        return ca_node_reaches(root->src[0], target, max_depth - 1) ||
               ca_node_reaches(root->src[1], target, max_depth - 1);
    }
    return false;
}

bool match_cache_aware_conformer_graph(const ggml_cgraph* cgraph, MatchedCacheAwareConfGraph& out) {
    out = MatchedCacheAwareConfGraph{};
    if (!cgraph) return false;
    auto* cg = const_cast<ggml_cgraph*>(cgraph);
    const int n_nodes = ggml_graph_n_nodes(cg);
    if (n_nodes < 120) return false;

    // 1. Locate Prompt-Adapter + Linear-Projector tail:
    //    out_proj <- prompt_l2 <- ReLU <- prompt_l1 <- CONCAT(x_enc, prompt_leaf)
    const ggml_tensor* x_enc = nullptr;
    for (int ni = n_nodes - 1; ni >= 0; --ni) {
        const ggml_tensor* cand = ggml_graph_node(cg, ni);
        if (!cand || cand->type != GGML_TYPE_F32 || cand->ne[2] != 1 || cand->ne[3] != 1) continue;
        const ggml_tensor* p2_out = nullptr;
        const ggml_tensor* op_w = nullptr;
        const ggml_tensor* op_b = nullptr;
        if (!ca_match_linear(cand, p2_out, op_w, op_b)) continue;
        const ggml_tensor* act_out = nullptr;
        const ggml_tensor* p2_w = nullptr;
        const ggml_tensor* p2_b = nullptr;
        if (!ca_match_linear(p2_out, act_out, p2_w, p2_b)) continue;
        const ggml_tensor* p1_out = nullptr;
        if (!ca_match_unary(act_out, GGML_UNARY_OP_RELU, p1_out)) continue;
        const ggml_tensor* cat_node = nullptr;
        const ggml_tensor* p1_w = nullptr;
        const ggml_tensor* p1_b = nullptr;
        if (!ca_match_linear(p1_out, cat_node, p1_w, p1_b)) continue;
        cat_node = ca_strip_reshape(cat_node);
        if (!cat_node || cat_node->op != GGML_OP_CONCAT || !cat_node->src[0] || !cat_node->src[1]) continue;
        if (ca_op_i32(cat_node, 0) != 0) continue;
        const ggml_tensor* s0 = ca_strip_reshape(cat_node->src[0]);
        const ggml_tensor* s1 = ca_strip_reshape(cat_node->src[1]);
        const ggml_tensor* enc_cand = nullptr;
        const ggml_tensor* prompt_cand = nullptr;
        if (ca_is_leaf(s1) && !ca_is_leaf(s0)) {
            enc_cand = s0;
            prompt_cand = s1;
        } else if (ca_is_leaf(s0) && !ca_is_leaf(s1)) {
            enc_cand = s1;
            prompt_cand = s0;
        } else {
            continue;
        }
        if (prompt_cand->type != GGML_TYPE_F32 || enc_cand->ne[2] != 1 || enc_cand->ne[3] != 1) continue;
        const uint32_t H = static_cast<uint32_t>(enc_cand->ne[0]);
        const uint32_t S = static_cast<uint32_t>(enc_cand->ne[1]);
        const uint32_t Dp = static_cast<uint32_t>(prompt_cand->ne[0]);
        const uint32_t Dpm = static_cast<uint32_t>(p1_w->ne[1]);
        const uint32_t Dout = static_cast<uint32_t>(op_w->ne[1]);
        if (H < 128u || (H % 16u) != 0 || S == 0 || Dp == 0 ||
            ((H + Dp) % 16u) != 0 || (Dpm % 16u) != 0 || (Dout % 16u) != 0 ||
            static_cast<uint32_t>(p1_w->ne[0]) != H + Dp ||
            static_cast<uint32_t>(p2_w->ne[0]) != Dpm ||
            static_cast<uint32_t>(p2_w->ne[1]) != H ||
            static_cast<uint32_t>(op_w->ne[0]) != H ||
            prompt_cand->ne[1] != static_cast<int64_t>(S)) {
            continue;
        }
        out.output = cand;
        out.H = H;
        out.S = S;
        out.prompt_dim = Dp;
        out.prompt_mid = Dpm;
        out.out_dim = Dout;
        out.prompt = prompt_cand;
        out.prompt_l1_w = p1_w;
        out.prompt_l1_b = p1_b;
        out.prompt_l2_w = p2_w;
        out.prompt_l2_b = p2_b;
        out.out_proj_w = op_w;
        out.out_proj_b = op_b;
        x_enc = enc_cand;
        break;
    }
    if (!x_enc) return false;

    const uint32_t H = out.H;
    const uint32_t S = out.S;

    // 2. Match Conformer layers backwards from x_enc
    std::vector<CaConfLayer> rev_layers;
    rev_layers.reserve(32u);

    auto match_one_layer = [&](const ggml_tensor* layer_out, const ggml_tensor*& out_prev_x,
                               CaConfLayer& ly) -> bool {
        const ggml_tensor* post_ff2 = nullptr;
        if (!ca_match_layernorm(layer_out, post_ff2, ly.out_norm_w, ly.out_norm_b, ly.out_norm_eps)) {
            return false;
        }
        if (!post_ff2 || post_ff2->op != GGML_OP_ADD || !post_ff2->src[0] || !post_ff2->src[1]) {
            return false;
        }
        const ggml_tensor* post_conv = nullptr;
        if (ca_match_silu_ffn(post_ff2->src[1], post_ff2->src[0], ly.ffn2)) {
            post_conv = post_ff2->src[0];
        } else if (ca_match_silu_ffn(post_ff2->src[0], post_ff2->src[1], ly.ffn2)) {
            post_conv = post_ff2->src[1];
        } else {
            return false;
        }

        // Conv module residual
        post_conv = ca_strip_reshape(post_conv);
        if (!post_conv || post_conv->op != GGML_OP_ADD || !post_conv->src[0] || !post_conv->src[1]) {
            return false;
        }
        auto match_conv_branch = [&](const ggml_tensor* br, const ggml_tensor* exp_in) -> bool {
            const ggml_tensor* act_out = nullptr;
            if (!ca_match_linear(br, act_out, ly.conv_pw2_w, ly.conv_pw2_b)) return false;
            const ggml_tensor* ln_out = nullptr;
            if (!ca_match_unary(act_out, GGML_UNARY_OP_SILU, ln_out)) return false;
            const ggml_tensor* post_dw = nullptr;
            if (!ca_match_layernorm(ln_out, post_dw, ly.conv_post_ln_w, ly.conv_post_ln_b, ly.conv_post_ln_eps)) {
                return false;
            }
            const ggml_tensor* dw_out = ca_strip_views(post_dw, true);
            if (!dw_out || dw_out->op != GGML_OP_CONV_2D_DW || !dw_out->src[0] || !dw_out->src[1]) {
                return false;
            }
            const ggml_tensor* dw_w = ca_strip_views(dw_out->src[0], true);
            if (!ca_is_leaf(dw_w)) return false;
            ly.conv_dw_w = dw_w;
            ly.conv_kernel = static_cast<uint32_t>(dw_out->src[0]->ne[0]);
            if (ly.conv_kernel < 2u) return false;

            const ggml_tensor* dw_in = ca_strip_views(dw_out->src[1], true);
            if (!dw_in) return false;
            if (dw_in->op == GGML_OP_PAD && dw_in->src[0]) {
                ly.conv_pad_left = static_cast<uint32_t>(ca_op_i32(dw_in, 0));
                ly.conv_pad_right = static_cast<uint32_t>(ca_op_i32(dw_in, 1));
                dw_in = dw_in->src[0];
            } else if (dw_in->op == GGML_OP_CONCAT && dw_in->src[0] && dw_in->src[1] && ca_op_i32(dw_in, 0) == 0) {
                const ggml_tensor* c_in = ca_strip_views(dw_in->src[0], true);
                if (!ca_is_leaf(c_in) || c_in->type != GGML_TYPE_F32 ||
                    static_cast<uint32_t>(c_in->ne[0]) != ly.conv_kernel - 1u ||
                    static_cast<uint32_t>(c_in->ne[1]) != H || c_in->ne[2] != 1) {
                    return false;
                }
                ly.conv_cache_in = c_in;
                ly.conv_pad_left = ly.conv_kernel - 1u;
                ly.conv_pad_right = 0u;
                dw_in = dw_in->src[1];
            } else {
                return false;
            }
            if (ly.conv_pad_left + ly.conv_pad_right != ly.conv_kernel - 1u) return false;

            const ggml_tensor* glu_out = ca_strip_views(dw_in, true);
            const ggml_tensor* km_in = nullptr;
            const ggml_tensor* km_t = nullptr;
            if (ca_match_mask_mul(glu_out, km_in, km_t)) {
                if (!out.keep_mask) out.keep_mask = km_t;
                else if (out.keep_mask != km_t) return false;
                glu_out = ca_strip_reshape(km_in);
            }
            if (!glu_out || glu_out->op != GGML_OP_MUL || !glu_out->src[0] || !glu_out->src[1]) return false;
            const ggml_tensor* val_v = glu_out->src[0];
            const ggml_tensor* gate_sig = glu_out->src[1];
            const ggml_tensor* gate_v = nullptr;
            if (!ca_match_unary(gate_sig, GGML_UNARY_OP_SIGMOID, gate_v)) {
                std::swap(val_v, gate_sig);
                if (!ca_match_unary(gate_sig, GGML_UNARY_OP_SIGMOID, gate_v)) return false;
            }
            const ggml_tensor* pw1_a = ca_strip_views(val_v, true);
            const ggml_tensor* pw1_b = ca_strip_views(gate_v, true);
            if (!pw1_a || pw1_a != pw1_b) return false;
            const ggml_tensor* pre_ln = nullptr;
            if (!ca_match_linear(pw1_a, pre_ln, ly.conv_pw1_w, ly.conv_pw1_b)) return false;
            if (ly.conv_pw1_w->ne[1] != static_cast<int64_t>(2u * H)) return false;
            const ggml_tensor* x_in = nullptr;
            if (!ca_match_layernorm(pre_ln, x_in, ly.conv_norm_w, ly.conv_norm_b, ly.conv_norm_eps)) return false;
            return ca_strip_reshape(x_in) == ca_strip_reshape(exp_in);
        };
        const ggml_tensor* post_attn = nullptr;
        if (match_conv_branch(post_conv->src[1], post_conv->src[0])) {
            post_attn = post_conv->src[0];
        } else if (match_conv_branch(post_conv->src[0], post_conv->src[1])) {
            post_attn = post_conv->src[1];
        } else {
            return false;
        }

        // RelPos Self-Attention residual
        post_attn = ca_strip_reshape(post_attn);
        if (!post_attn || post_attn->op != GGML_OP_ADD || !post_attn->src[0] || !post_attn->src[1]) return false;
        auto match_attn_branch = [&](const ggml_tensor* br, const ggml_tensor* exp_in) -> bool {
            const ggml_tensor* ctx_flat = nullptr;
            if (!ca_match_linear(br, ctx_flat, ly.o_w, ly.o_b)) return false;
            // Optional query_keep_mask applied to attention context before out_proj (offline mode)
            {
                const ggml_tensor* km_in = nullptr;
                const ggml_tensor* km_t = nullptr;
                if (ca_match_mask_mul(ctx_flat, km_in, km_t)) {
                    if (!out.keep_mask) out.keep_mask = km_t;
                    else if (out.keep_mask != km_t) return false;
                    ctx_flat = km_in;
                }
            }
            const ggml_tensor* ctx_node = ca_strip_views(ctx_flat, true);
            if (!ctx_node || ctx_node->op != GGML_OP_MUL_MAT || !ctx_node->src[0] || !ctx_node->src[1]) return false;
            const ggml_tensor* sm = ca_strip_views(ctx_node->src[1], true);
            const ggml_tensor* v_src = ctx_node->src[0];
            if (!sm || sm->op != GGML_OP_SOFT_MAX) {
                sm = ca_strip_views(ctx_node->src[0], true);
                v_src = ctx_node->src[1];
            }
            if (!sm || sm->op != GGML_OP_SOFT_MAX || !sm->src[0] || !sm->src[1]) return false;
            ly.attn_scale = ca_op_f32(sm, 0);
            const ggml_tensor* mask_leaf = ca_strip_views(sm->src[1], true);
            if (!ca_is_leaf(mask_leaf) || mask_leaf->type != GGML_TYPE_F32 ||
                mask_leaf->ne[1] != static_cast<int64_t>(S) || mask_leaf->ne[2] != 1) {
                return false;
            }
            const uint32_t S_kv = static_cast<uint32_t>(mask_leaf->ne[0]);
            if (S_kv < S) return false;
            if (out.S_kv == 0) {
                out.S_kv = S_kv;
                out.S_prefix = S_kv - S;
                out.attn_mask_2d = mask_leaf;
            } else if (out.S_kv != S_kv || out.attn_mask_2d != mask_leaf) {
                return false;
            }

            const ggml_tensor* scores = ca_strip_views(sm->src[0], true);
            if (!scores || scores->op != GGML_OP_ADD || !scores->src[0] || !scores->src[1]) return false;
            const ggml_tensor* ac_mm = nullptr;
            const ggml_tensor* bd_mm = nullptr;
            if (ca_trace_bd_mm(scores->src[1], S, S_kv, bd_mm)) {
                ac_mm = ca_strip_views(scores->src[0], true);
            } else if (ca_trace_bd_mm(scores->src[0], S, S_kv, bd_mm)) {
                ac_mm = ca_strip_views(scores->src[1], true);
            } else {
                return false;
            }
            if (!ac_mm || ac_mm->op != GGML_OP_MUL_MAT || !ac_mm->src[0] || !ac_mm->src[1]) return false;
            const uint32_t n_heads = static_cast<uint32_t>(ac_mm->ne[2]);
            if (n_heads == 0 || (H % n_heads) != 0) return false;
            const uint32_t head_dim = H / n_heads;
            if ((head_dim % 8u) != 0) return false;
            if (out.n_heads == 0) {
                out.n_heads = n_heads;
                out.head_dim = head_dim;
            } else if (out.n_heads != n_heads || out.head_dim != head_dim) {
                return false;
            }

            auto extract_q_bias = [&](const ggml_tensor* t, const ggml_tensor*& out_qh,
                                      const ggml_tensor*& out_pb) -> bool {
                const ggml_tensor* u = ca_strip_views(t, true);
                if (!u || u->op != GGML_OP_ADD || !u->src[0] || !u->src[1]) return false;
                auto get_pb = [](const ggml_tensor* x) -> const ggml_tensor* {
                    if (x && x->op == GGML_OP_REPEAT && x->src[0]) x = x->src[0];
                    x = ca_strip_views(x, true);
                    return ca_is_leaf(x) ? x : nullptr;
                };
                if (const ggml_tensor* b1 = get_pb(u->src[1])) {
                    out_pb = b1;
                    out_qh = u->src[0];
                    return true;
                }
                if (const ggml_tensor* b0 = get_pb(u->src[0])) {
                    out_pb = b0;
                    out_qh = u->src[1];
                    return true;
                }
                return false;
            };
            const ggml_tensor* q_u = nullptr;
            const ggml_tensor* q_v = nullptr;
            const ggml_tensor* k_h = nullptr;
            const ggml_tensor* p_h = nullptr;
            if (extract_q_bias(ac_mm->src[1], q_u, ly.pos_bias_u)) {
                k_h = ac_mm->src[0];
            } else if (extract_q_bias(ac_mm->src[0], q_u, ly.pos_bias_u)) {
                k_h = ac_mm->src[1];
            } else {
                return false;
            }
            if (extract_q_bias(bd_mm->src[1], q_v, ly.pos_bias_v)) {
                p_h = bd_mm->src[0];
            } else if (extract_q_bias(bd_mm->src[0], q_v, ly.pos_bias_v)) {
                p_h = bd_mm->src[1];
            } else {
                return false;
            }

            const ggml_tensor* p_leaf = ca_strip_views(p_h, true);
            if (!ca_is_leaf(p_leaf) || p_leaf->type != GGML_TYPE_F32 ||
                p_leaf->ne[0] != static_cast<int64_t>(H) ||
                p_leaf->ne[1] != static_cast<int64_t>(2u * S_kv - 1u)) {
                return false;
            }
            ly.projected_pos_emb = p_leaf;

            // Unwrap optional streaming KV cache concat: CONCAT(dim=1, cache_leaf, cur_heads)
            const ggml_tensor* k_stripped = ca_strip_views(k_h, true);
            const ggml_tensor* v_stripped = ca_strip_views(v_src, true);
            if (out.S_prefix > 0) {
                if (!k_stripped || k_stripped->op != GGML_OP_CONCAT || ca_op_i32(k_stripped, 0) != 1 ||
                    !v_stripped || v_stripped->op != GGML_OP_CONCAT || ca_op_i32(v_stripped, 0) != 1) {
                    return false;
                }
                const ggml_tensor* kc = ca_strip_views(k_stripped->src[0], true);
                const ggml_tensor* vc = ca_strip_views(v_stripped->src[0], true);
                if (!ca_is_leaf(kc) || !ca_is_leaf(vc) ||
                    kc->type != GGML_TYPE_F32 || vc->type != GGML_TYPE_F32 ||
                    kc->ne[0] != static_cast<int64_t>(head_dim) ||
                    kc->ne[1] != static_cast<int64_t>(out.S_prefix) ||
                    kc->ne[2] != static_cast<int64_t>(n_heads) ||
                    vc->ne[0] != static_cast<int64_t>(head_dim) ||
                    vc->ne[1] != static_cast<int64_t>(out.S_prefix) ||
                    vc->ne[2] != static_cast<int64_t>(n_heads)) {
                    return false;
                }
                ly.k_cache_in = kc;
                ly.v_cache_in = vc;
                k_stripped = ca_strip_views(k_stripped->src[1], true);
                v_stripped = ca_strip_views(v_stripped->src[1], true);
            }

            const ggml_tensor* q_base = ca_strip_views(q_u, true);
            const ggml_tensor* qv_base = ca_strip_views(q_v, true);
            if (!q_base || q_base != qv_base) return false;
            const ggml_tensor* q_ln = nullptr;
            const ggml_tensor* k_ln = nullptr;
            const ggml_tensor* v_ln = nullptr;
            if (!ca_match_linear(q_base, q_ln, ly.q_w, ly.q_b)) return false;
            if (!ca_match_linear(k_stripped, k_ln, ly.k_w, ly.k_b)) return false;
            if (!ca_match_linear(v_stripped, v_ln, ly.v_w, ly.v_b)) return false;
            if (ca_strip_reshape(k_ln) != ca_strip_reshape(q_ln) ||
                ca_strip_reshape(v_ln) != ca_strip_reshape(q_ln)) {
                return false;
            }
            const ggml_tensor* x_in = nullptr;
            if (!ca_match_layernorm(q_ln, x_in, ly.attn_norm_w, ly.attn_norm_b, ly.attn_norm_eps)) return false;
            return ca_strip_reshape(x_in) == ca_strip_reshape(exp_in);
        };
        const ggml_tensor* post_ff1 = nullptr;
        if (match_attn_branch(post_attn->src[1], post_attn->src[0])) {
            post_ff1 = post_attn->src[0];
        } else if (match_attn_branch(post_attn->src[0], post_attn->src[1])) {
            post_ff1 = post_attn->src[1];
        } else {
            return false;
        }

        post_ff1 = ca_strip_reshape(post_ff1);
        if (!post_ff1 || post_ff1->op != GGML_OP_ADD || !post_ff1->src[0] || !post_ff1->src[1]) return false;
        if (ca_match_silu_ffn(post_ff1->src[1], post_ff1->src[0], ly.ffn1)) {
            out_prev_x = post_ff1->src[0];
            return true;
        }
        if (ca_match_silu_ffn(post_ff1->src[0], post_ff1->src[1], ly.ffn1)) {
            out_prev_x = post_ff1->src[1];
            return true;
        }
        return false;
    };

    const ggml_tensor* cursor = x_enc;
    while (cursor) {
        CaConfLayer ly;
        const ggml_tensor* prev_x = nullptr;
        if (!match_one_layer(cursor, prev_x, ly)) break;
        rev_layers.push_back(ly);
        cursor = prev_x;
    }
    if (rev_layers.size() < 2u) return false;
    out.layers.assign(rev_layers.rbegin(), rev_layers.rend());
    out.is_streaming = (out.S_prefix > 0);
    for (const auto& ly : out.layers) {
        const bool has_stream = (ly.k_cache_in != nullptr && ly.v_cache_in != nullptr && ly.conv_cache_in != nullptr);
        if (has_stream != out.is_streaming) return false;
    }

    // 3. Match Pre-Encoder Linear + 2D Causal Subsampling Stem
    const ggml_tensor* stem_flat = nullptr;
    if (!ca_match_linear(cursor, stem_flat, out.pre_enc_w, out.pre_enc_b)) return false;
    const ggml_tensor* stem_cur = ca_strip_views(stem_flat, true);

    std::vector<CaStemStage> rev_stem;
    while (stem_cur && !ca_is_leaf(stem_cur)) {
        CaStemStage st;
        const ggml_tensor* p = ca_strip_reshape(stem_cur);

        const ggml_tensor* relu_in = nullptr;
        if (ca_match_unary(p, GGML_UNARY_OP_RELU, relu_in)) {
            st.has_relu = true;
            p = ca_strip_reshape(relu_in);
        }
        const ggml_tensor* tm_in = nullptr;
        const ggml_tensor* tm_mask = nullptr;
        if (ca_match_mask_mul(p, tm_in, tm_mask)) {
            st.time_mask = tm_mask;
            p = ca_strip_reshape(tm_in);
        }
        // Optional bias add
        if (p && p->op == GGML_OP_ADD && p->src[0] && p->src[1]) {
            auto get_b = [](const ggml_tensor* x) -> const ggml_tensor* {
                if (x && x->op == GGML_OP_REPEAT && x->src[0]) x = x->src[0];
                x = ca_strip_views(x, true);
                return ca_is_leaf(x) ? x : nullptr;
            };
            if (const ggml_tensor* b1 = get_b(p->src[1])) {
                st.bias = b1;
                p = ca_strip_reshape(p->src[0]);
            } else if (const ggml_tensor* b0 = get_b(p->src[0])) {
                st.bias = b0;
                p = ca_strip_reshape(p->src[1]);
            }
        }
        const ggml_tensor* conv_in = nullptr;
        if (p && p->op == GGML_OP_CONV_2D_DW && p->src[0] && p->src[1]) {
            st.is_dw = true;
            st.weight = ca_strip_views(p->src[0], true);
            conv_in = p->src[1];
            st.sw = static_cast<uint32_t>(ca_op_i32(p, 0));
            st.sh = static_cast<uint32_t>(ca_op_i32(p, 1));
            const uint32_t pw = static_cast<uint32_t>(ca_op_i32(p, 2));
            const uint32_t ph = static_cast<uint32_t>(ca_op_i32(p, 3));
            st.dw = static_cast<uint32_t>(ca_op_i32(p, 4));
            st.dh = static_cast<uint32_t>(ca_op_i32(p, 5));
            st.pad_left = pw;
            st.pad_right = pw;
            st.pad_top = ph;
            st.pad_bottom = ph;
            st.kw = static_cast<uint32_t>(st.weight->ne[0]);
            st.kh = static_cast<uint32_t>(st.weight->ne[1]);
            st.in_c = static_cast<uint32_t>(p->ne[2]);
            st.out_c = static_cast<uint32_t>(p->ne[2]);
            st.out_w = static_cast<uint32_t>(p->ne[0]);
            st.out_h = static_cast<uint32_t>(p->ne[1]);
        } else {
            uint32_t pw = 0, ph = 0;
            if (!ca_match_conv2d(p, st.weight, conv_in, st.sw, st.sh, pw, ph, st.dw, st.dh)) {
                return false;
            }
            st.pad_left = pw;
            st.pad_right = pw;
            st.pad_top = ph;
            st.pad_bottom = ph;
            st.kw = static_cast<uint32_t>(st.weight->ne[0]);
            st.kh = static_cast<uint32_t>(st.weight->ne[1]);
            st.in_c = static_cast<uint32_t>(st.weight->ne[2]);
            st.out_c = static_cast<uint32_t>(st.weight->ne[3]);
            st.out_w = static_cast<uint32_t>(p->ne[0]);
            st.out_h = static_cast<uint32_t>(p->ne[1]);
            if (st.kw == 1u && st.kh == 1u && st.sw == 1u && st.sh == 1u && pw == 0u && ph == 0u &&
                (st.in_c % 16u) == 0 && (st.out_c % 16u) == 0) {
                st.is_pw1x1 = true;
            }
        }
        if (!ca_is_leaf(st.weight)) return false;

        // Unwrap explicit causal padding (offline) or streaming cache concat (streaming)
        const ggml_tensor* prev = ca_strip_reshape(conv_in);
        if (!st.is_pw1x1) {
            if (prev->op == GGML_OP_PAD && prev->src[0]) {
                if (out.is_streaming) return false;
                st.pad_left += static_cast<uint32_t>(ca_op_i32(prev, 0));
                st.pad_right += static_cast<uint32_t>(ca_op_i32(prev, 1));
                st.pad_top += static_cast<uint32_t>(ca_op_i32(prev, 2));
                st.pad_bottom += static_cast<uint32_t>(ca_op_i32(prev, 3));
                prev = ca_strip_reshape(prev->src[0]);
            } else if (prev->op == GGML_OP_CONCAT && prev->src[0] && prev->src[1] && ca_op_i32(prev, 0) == 1) {
                if (!out.is_streaming) return false;
                const ggml_tensor* inner = prev;
                if (ca_is_zero_prefix_node(prev->src[0])) {
                    st.has_zero_time_prefix = true;
                    inner = ca_strip_reshape(prev->src[1]);
                }
                if (!inner || inner->op != GGML_OP_CONCAT || ca_op_i32(inner, 0) != 1 ||
                    !inner->src[0] || !inner->src[1]) {
                    return false;
                }
                const ggml_tensor* sc = ca_strip_views(inner->src[0], true);
                const ggml_tensor* pf = ca_strip_reshape(inner->src[1]);
                if (!ca_is_leaf(sc) || sc->type != GGML_TYPE_F32 || sc->ne[1] != 1 ||
                    !pf || pf->op != GGML_OP_PAD || !pf->src[0] ||
                    ca_op_i32(pf, 2) != 0 || ca_op_i32(pf, 3) != 0) {
                    return false;
                }
                st.sub_cache_in = sc;
                st.pad_freq_node = pf;
                st.pad_left = static_cast<uint32_t>(ca_op_i32(pf, 0));
                st.pad_right = static_cast<uint32_t>(ca_op_i32(pf, 1));
                prev = ca_strip_reshape(pf->src[0]);
            }
        }

        st.in_w = static_cast<uint32_t>(prev->ne[0]);
        st.in_h = static_cast<uint32_t>(prev->ne[1]);
        rev_stem.push_back(st);
        stem_cur = prev;
    }
    if (rev_stem.empty() || !ca_is_leaf(stem_cur) || stem_cur->type != GGML_TYPE_F32 ||
        stem_cur->ne[2] != 1 || stem_cur->ne[3] != 1) {
        return false;
    }
    out.input = stem_cur;
    out.in_feat = static_cast<uint32_t>(stem_cur->ne[0]);
    out.in_frames = static_cast<uint32_t>(stem_cur->ne[1]);
    out.stem_stages.assign(rev_stem.rbegin(), rev_stem.rend());
    if (out.stem_stages.front().in_c != 1u) return false;
    if (out.stem_stages.back().out_h != S) return false;
    if (out.is_streaming) {
        out.first_chunk = out.stem_stages.front().has_zero_time_prefix;
        for (const auto& st : out.stem_stages) {
            if (!st.is_pw1x1) {
                if (!st.sub_cache_in || !st.pad_freq_node || st.has_zero_time_prefix != out.first_chunk) {
                    return false;
                }
            }
        }
    }

    // 4. In streaming mode, bind all next_*_cache output nodes in cgraph
    if (out.is_streaming) {
        size_t unmatched_outputs = 0;
        for (int ni = 0; ni < n_nodes; ++ni) {
            const ggml_tensor* nd = ggml_graph_node(cg, ni);
            if (!nd || ca_is_leaf(nd) || nd == out.output) continue;
            if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) continue;
            bool matched = false;
            for (auto& st : out.stem_stages) {
                if (!st.is_pw1x1 && !st.sub_cache_out &&
                    ggml_nelements(nd) == ggml_nelements(st.sub_cache_in) &&
                    ca_node_reaches(nd, st.pad_freq_node, 6)) {
                    st.sub_cache_out = nd;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                for (auto& ly : out.layers) {
                    if (!ly.k_cache_out && ggml_nelements(nd) == ggml_nelements(ly.k_cache_in) &&
                        ca_node_reaches(nd, ly.k_cache_in, 6)) {
                        ly.k_cache_out = nd;
                        matched = true;
                        break;
                    }
                    if (!ly.v_cache_out && ggml_nelements(nd) == ggml_nelements(ly.v_cache_in) &&
                        ca_node_reaches(nd, ly.v_cache_in, 6)) {
                        ly.v_cache_out = nd;
                        matched = true;
                        break;
                    }
                    if (!ly.conv_cache_out && ggml_nelements(nd) == ggml_nelements(ly.conv_cache_in) &&
                        ca_node_reaches(nd, ly.conv_cache_in, 8)) {
                        ly.conv_cache_out = nd;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) ++unmatched_outputs;
        }
        if (unmatched_outputs > 0) return false;
        for (const auto& st : out.stem_stages) {
            if (!st.is_pw1x1 && !st.sub_cache_out) return false;
        }
        for (const auto& ly : out.layers) {
            if (!ly.k_cache_out || !ly.v_cache_out || !ly.conv_cache_out) return false;
        }
    }

    // Compute structural hash
    uint64_t h = 0x517cc1b727220a95ULL;
    h = mix_hash(h, out.is_streaming ? 1ULL : 0ULL);
    h = mix_hash(h, out.first_chunk ? 1ULL : 0ULL);
    h = mix_hash(h, out.in_frames);
    h = mix_hash(h, out.in_feat);
    h = mix_hash(h, out.S);
    h = mix_hash(h, out.S_kv);
    h = mix_hash(h, out.H);
    h = mix_hash(h, out.n_heads);
    h = mix_hash(h, out.head_dim);
    h = mix_hash(h, out.prompt_dim);
    h = mix_hash(h, out.prompt_mid);
    h = mix_hash(h, out.out_dim);
    h = mix_hash(h, out.stem_stages.size());
    h = mix_hash(h, out.layers.size());
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.pre_enc_w->data));
    h = mix_hash(h, reinterpret_cast<uintptr_t>(out.out_proj_w->data));
    for (const auto& st : out.stem_stages) {
        h = mix_hash(h, (static_cast<uint64_t>(st.is_dw) << 2) | (static_cast<uint64_t>(st.is_pw1x1) << 1) | st.has_relu);
        h = mix_hash(h, st.in_h);
        h = mix_hash(h, st.in_w);
        h = mix_hash(h, st.out_h);
        h = mix_hash(h, st.out_w);
        h = mix_hash(h, st.pad_top | (st.pad_bottom << 8) | (st.pad_left << 16) | (st.pad_right << 24));
        h = mix_hash(h, reinterpret_cast<uintptr_t>(st.weight->data));
    }
    for (const auto& ly : out.layers) {
        h = mix_hash(h, ly.conv_kernel);
        h = mix_hash(h, ly.ffn1.ffn_size);
        h = mix_hash(h, reinterpret_cast<uintptr_t>(ly.q_w->data));
        h = mix_hash(h, reinterpret_cast<uintptr_t>(ly.conv_dw_w->data));
    }
    out.structural_hash = h;
    return true;
}

bool try_execute_audio_cache_aware_conformer(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    MatchedCacheAwareConfGraph g;
    if (!match_cache_aware_conformer_graph(cgraph, g)) {
        return false;
    }

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;

    ggml_backend_buffer_t w_ggml_buf = g.pre_enc_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf || !wbuf->ion.valid()) return false;

    ggml_backend_buffer_t s_ggml_buf = g.output->buffer;
    BufferContext* sbuf = find_buffer(s_ggml_buf);
    if (!sbuf || !sbuf->ion.valid()) return false;

    auto check_w = [&](const ggml_tensor* t) { return !t || t->buffer == w_ggml_buf; };
    auto check_s = [&](const ggml_tensor* t) { return !t || t->buffer == s_ggml_buf; };
    if (!check_w(g.pre_enc_w) || !check_w(g.prompt_l1_w) || !check_w(g.prompt_l2_w) || !check_w(g.out_proj_w)) {
        return false;
    }
    if (!check_s(g.input) || !check_s(g.prompt) || !check_s(g.output)) return false;
    for (const auto& st : g.stem_stages) {
        if (st.is_dw && (st.in_c % 16u) != 0) return false;
        if (g.is_streaming && !st.is_pw1x1 && (!check_s(st.sub_cache_in) || !check_s(st.sub_cache_out))) {
            return false;
        }
    }
    for (const auto& ly : g.layers) {
        if (!check_w(ly.ffn1.fc1_w) || !check_w(ly.ffn1.fc2_w) ||
            !check_w(ly.q_w) || !check_w(ly.k_w) || !check_w(ly.v_w) || !check_w(ly.o_w) ||
            !check_w(ly.conv_pw1_w) || !check_w(ly.conv_pw2_w) ||
            !check_w(ly.ffn2.fc1_w) || !check_w(ly.ffn2.fc2_w)) {
            return false;
        }
        if (!check_s(ly.projected_pos_emb)) return false;
        if (g.is_streaming && (!check_s(ly.k_cache_in) || !check_s(ly.v_cache_in) || !check_s(ly.conv_cache_in) ||
                               !check_s(ly.k_cache_out) || !check_s(ly.v_cache_out) || !check_s(ly.conv_cache_out))) {
            return false;
        }
    }

    constexpr uint8_t kTagStreamState = 11u;
    uint64_t pkey = g.structural_hash;
    pkey = mix_hash(pkey, wbuf->base_addr);
    pkey = mix_hash(pkey, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());
    pkey = mix_hash(pkey, sbuf->offset_of(g.input));
    pkey = mix_hash(pkey, sbuf->offset_of(g.prompt));
    pkey = mix_hash(pkey, sbuf->offset_of(g.output));
    for (const auto& st : g.stem_stages) {
        if (g.is_streaming && !st.is_pw1x1) {
            pkey = mix_hash(pkey, sbuf->offset_of(st.sub_cache_in));
            pkey = mix_hash(pkey, sbuf->offset_of(st.sub_cache_out));
        }
    }
    for (const auto& ly : g.layers) {
        pkey = mix_hash(pkey, sbuf->offset_of(ly.projected_pos_emb));
        if (g.is_streaming) {
            pkey = mix_hash(pkey, sbuf->offset_of(ly.k_cache_in));
            pkey = mix_hash(pkey, sbuf->offset_of(ly.v_cache_in));
            pkey = mix_hash(pkey, sbuf->offset_of(ly.conv_cache_in));
            pkey = mix_hash(pkey, sbuf->offset_of(ly.k_cache_out));
            pkey = mix_hash(pkey, sbuf->offset_of(ly.v_cache_out));
            pkey = mix_hash(pkey, sbuf->offset_of(ly.conv_cache_out));
        }
    }

    auto& extras = get_ca_extras_state(ctx);
    std::lock_guard<std::mutex> elk(extras.mu);
    auto it = extras.conf_plans.find(pkey);
    if (it == extras.conf_plans.end()) {
        if (extras.conf_plans.size() >= CaExtrasState::kMaxConfPlans && !extras.conf_lru.empty()) {
            rt->sync_if_inflight();
            extras.conf_plans.erase(extras.conf_lru.front());
            extras.conf_lru.pop_front();
        }

        CacheAwareConfPlan plan;
        plan.key = pkey;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.S = g.S;
        plan.S_kv = g.S_kv;
        plan.is_streaming = g.is_streaming;
        plan.tracked_buffers.push_back(w_ggml_buf);

        const auto attn_sp = plan_relpos_self_attn_scratch(g.S, g.n_heads, g.head_dim, g.S_kv);
        plan.S_pad = attn_sp.s_pad;

        // 1. Build 2D linear weight slab
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 10u + 4u);
        wreqs.push_back({g.pre_enc_w, 0u});
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.ffn1.fc1_w, 0u});
            wreqs.push_back({ly.ffn1.fc2_w, 0u});
            wreqs.push_back({ly.q_w, 0u});
            wreqs.push_back({ly.k_w, 0u});
            wreqs.push_back({ly.v_w, 0u});
            wreqs.push_back({ly.o_w, 0u});
            wreqs.push_back({ly.conv_pw1_w, 0u});
            wreqs.push_back({ly.conv_pw2_w, 0u});
            wreqs.push_back({ly.ffn2.fc1_w, 0u});
            wreqs.push_back({ly.ffn2.fc2_w, 0u});
        }
        wreqs.push_back({g.prompt_l1_w, 0u});
        wreqs.push_back({g.prompt_l2_w, 0u});
        wreqs.push_back({g.out_proj_w, 0u});
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return false;
        }

        // 2. Pack stem conv weights + 1D norm/bias/pos_bias + DW1D weights into conv_w_ion
        struct Blob {
            uint64_t off = 0;
            std::vector<uint8_t> bytes;
        };
        std::vector<Blob> conv_blobs;
        uint64_t cw_cur = 0;
        auto stage_blob = [&](const void* data, size_t nbytes) -> uint64_t {
            cw_cur = align_up_sz(static_cast<size_t>(cw_cur), 256u);
            const uint64_t off = cw_cur;
            Blob b;
            b.off = off;
            b.bytes.resize(nbytes);
            std::memcpy(b.bytes.data(), data, nbytes);
            conv_blobs.push_back(std::move(b));
            cw_cur += nbytes;
            return off;
        };
        auto stage_f32 = [&](const ggml_tensor* t) -> uint64_t {
            if (!t) return 0ULL;
            auto v = fetch_tensor_as_f32_flat(t);
            return stage_blob(v.data(), v.size() * sizeof(float));
        };

        struct PackedStem {
            bool is_dw = false;
            bool is_pw1x1 = false;
            bool has_relu = false;
            bool has_mask = false;
            bool has_bias = false;
            uint32_t in_h = 0, in_w = 0, in_c = 0;
            uint32_t pad_h_in = 0, pad_w_in = 0;
            uint32_t pad_left = 0, pad_right = 0;
            uint32_t out_h = 0, out_w = 0, out_c = 0;
            uint32_t pw_m = 0, pw_k = 0, pw_n = 0;
            Conv2dConfig c2d_cfg;
            Conv2dScratchPlan c2d_sp;
            Conv2dDwConfig dw_cfg;
            Conv2dDwScratchPlan dw_sp;
            uint64_t w_off = 0, b_off = 0;
        };
        std::vector<PackedStem> stem_packed(g.stem_stages.size());
        uint64_t max_stem_elems = static_cast<uint64_t>(g.in_frames) * g.in_feat;
        uint64_t max_im2col_bytes = 0;
        uint64_t max_dw_scratch_bytes = 0;
        uint64_t max_sub_cf_elems = 0;

        for (size_t i = 0; i < g.stem_stages.size(); ++i) {
            const auto& st = g.stem_stages[i];
            auto& ps = stem_packed[i];
            ps.is_dw = st.is_dw;
            ps.is_pw1x1 = st.is_pw1x1;
            ps.has_relu = st.has_relu;
            ps.has_mask = (st.time_mask != nullptr);
            ps.has_bias = (st.bias != nullptr);
            ps.in_h = st.in_h;
            ps.in_w = st.in_w;
            ps.in_c = st.in_c;
            ps.pad_left = st.pad_left;
            ps.pad_right = st.pad_right;
            ps.out_h = st.out_h;
            ps.out_w = st.out_w;
            ps.out_c = st.out_c;

            auto w_f32 = fetch_tensor_as_f32_flat(st.weight);
            if (st.is_dw) {
                const uint32_t eff_ih = g.is_streaming ? (st.in_h + (g.first_chunk ? 2u : 1u)) : st.in_h;
                const uint32_t eff_iw = g.is_streaming ? (st.in_w + st.pad_left + st.pad_right) : st.in_w;
                ps.pad_h_in = eff_ih;
                ps.pad_w_in = eff_iw;
                ps.dw_cfg.IH = eff_ih;
                ps.dw_cfg.IW = eff_iw;
                ps.dw_cfg.C = st.in_c;
                ps.dw_cfg.KH = st.kh;
                ps.dw_cfg.KW = st.kw;
                ps.dw_cfg.stride_h = st.sh;
                ps.dw_cfg.stride_w = st.sw;
                ps.dw_cfg.pad_h = 0;
                ps.dw_cfg.pad_w = 0;
                if (g.is_streaming) {
                    ps.dw_cfg.pad_top = 0;
                    ps.dw_cfg.pad_bottom = 0;
                    ps.dw_cfg.pad_left = 0;
                    ps.dw_cfg.pad_right = 0;
                } else {
                    ps.dw_cfg.pad_top = static_cast<int32_t>(st.pad_top);
                    ps.dw_cfg.pad_bottom = static_cast<int32_t>(st.pad_bottom);
                    ps.dw_cfg.pad_left = static_cast<int32_t>(st.pad_left);
                    ps.dw_cfg.pad_right = static_cast<int32_t>(st.pad_right);
                }
                ps.dw_cfg.dil_h = st.dh;
                ps.dw_cfg.dil_w = st.dw;
                ps.dw_cfg.has_bias = ps.has_bias;
                ps.dw_cfg.post_act = ps.has_relu ? AudioConvAct::Relu : AudioConvAct::None;
                ps.dw_sp = plan_conv2d_dw_scratch(ps.dw_cfg);
                auto packed = pack_conv2d_dw_weight_to_f32(w_f32.data(), st.kw, st.kh, st.in_c);
                ps.w_off = stage_blob(packed.data(), packed.size() * sizeof(float));
                if (st.bias) ps.b_off = stage_f32(st.bias);
                max_stem_elems = std::max(max_stem_elems, static_cast<uint64_t>(eff_ih) * eff_iw * st.in_c);
                max_dw_scratch_bytes = std::max(max_dw_scratch_bytes, ps.dw_sp.scratch_bytes);
                max_sub_cf_elems = std::max(max_sub_cf_elems, static_cast<uint64_t>(st.in_c) * eff_iw);
            } else if (st.is_pw1x1) {
                ps.pw_m = st.out_h * st.out_w;
                ps.pw_k = st.in_c;
                ps.pw_n = st.out_c;
                std::vector<uint16_t> w_bf16(w_f32.size());
                f32_to_bf16_vec(w_f32.data(), w_bf16.data(), w_f32.size());
                ps.w_off = stage_blob(w_bf16.data(), w_bf16.size() * sizeof(uint16_t));
                if (st.bias) ps.b_off = stage_f32(st.bias);
            } else {
                const uint32_t eff_ih = g.is_streaming ? (st.in_h + (g.first_chunk ? 2u : 1u)) : st.in_h;
                const uint32_t eff_iw = g.is_streaming ? (st.in_w + st.pad_left + st.pad_right) : st.in_w;
                ps.pad_h_in = eff_ih;
                ps.pad_w_in = eff_iw;
                ps.c2d_cfg.N = 1u;
                ps.c2d_cfg.IH = eff_ih;
                ps.c2d_cfg.IW = eff_iw;
                ps.c2d_cfg.IC = st.in_c;
                ps.c2d_cfg.OC = st.out_c;
                ps.c2d_cfg.KH = st.kh;
                ps.c2d_cfg.KW = st.kw;
                ps.c2d_cfg.stride_h = st.sh;
                ps.c2d_cfg.stride_w = st.sw;
                if (g.is_streaming) {
                    ps.c2d_cfg.pad_top = 0;
                    ps.c2d_cfg.pad_bottom = 0;
                    ps.c2d_cfg.pad_left = 0;
                    ps.c2d_cfg.pad_right = 0;
                } else {
                    ps.c2d_cfg.pad_top = st.pad_top;
                    ps.c2d_cfg.pad_bottom = st.pad_bottom;
                    ps.c2d_cfg.pad_left = st.pad_left;
                    ps.c2d_cfg.pad_right = st.pad_right;
                }
                ps.c2d_cfg.dil_h = st.dh;
                ps.c2d_cfg.dil_w = st.dw;
                ps.c2d_cfg.input_is_nchw = false;
                ps.c2d_cfg.output_is_nchw = false;
                ps.c2d_cfg.has_bias = ps.has_bias;
                ps.c2d_cfg.post_act = ps.has_relu ? DiffusionActKind::Relu : DiffusionActKind::None;
                ps.c2d_sp = plan_conv2d_scratch(ps.c2d_cfg);
                std::vector<uint16_t> packed_w;
                repack_conv2d_weight_f32_to_bf16(w_f32.data(), st.kw, st.kh, st.in_c, st.out_c,
                                                 ps.c2d_sp.k_pad, ps.c2d_sp.oc_pad, packed_w);
                ps.w_off = stage_blob(packed_w.data(), packed_w.size() * sizeof(uint16_t));
                if (st.bias) {
                    std::vector<float> b_pad(ps.c2d_sp.oc_pad, 0.0f);
                    auto b_f32 = fetch_tensor_as_f32_flat(st.bias);
                    std::memcpy(b_pad.data(), b_f32.data(), std::min(b_pad.size(), b_f32.size()) * sizeof(float));
                    ps.b_off = stage_blob(b_pad.data(), b_pad.size() * sizeof(float));
                }
                max_stem_elems = std::max(max_stem_elems, static_cast<uint64_t>(eff_ih) * eff_iw * st.in_c);
                max_im2col_bytes = std::max(max_im2col_bytes, ps.c2d_sp.im2col_bytes);
            }
            max_stem_elems = std::max(max_stem_elems, static_cast<uint64_t>(st.out_h) * st.out_w * st.out_c);
        }

        const uint64_t off_pre_enc_b = stage_f32(g.pre_enc_b);
        const uint64_t off_pl1_b = stage_f32(g.prompt_l1_b);
        const uint64_t off_pl2_b = stage_f32(g.prompt_l2_b);
        const uint64_t off_out_proj_b = stage_f32(g.out_proj_b);

        struct LayerOffs {
            uint64_t ff1_nw = 0, ff1_nb = 0, ff1_b1 = 0, ff1_b2 = 0;
            uint64_t attn_nw = 0, attn_nb = 0, q_b = 0, k_b = 0, v_b = 0, o_b = 0;
            uint64_t pb_u = 0, pb_v = 0;
            uint64_t conv_nw = 0, conv_nb = 0, pw1_b = 0, dw_w = 0, dw_b = 0;
            uint64_t conv_pln_w = 0, conv_pln_b = 0, pw2_b = 0;
            uint64_t ff2_nw = 0, ff2_nb = 0, ff2_b1 = 0, ff2_b2 = 0;
            uint64_t out_nw = 0, out_nb = 0;
        };
        std::vector<LayerOffs> lpo(g.layers.size());
        uint32_t max_ffn = 0;
        uint32_t max_dw_k = 1;
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            auto& po = lpo[il];
            max_ffn = std::max({max_ffn, ly.ffn1.ffn_size, ly.ffn2.ffn_size});
            max_dw_k = std::max(max_dw_k, ly.conv_kernel);
            po.ff1_nw = stage_f32(ly.ffn1.norm_w);
            po.ff1_nb = stage_f32(ly.ffn1.norm_b);
            po.ff1_b1 = stage_f32(ly.ffn1.fc1_b);
            po.ff1_b2 = stage_f32(ly.ffn1.fc2_b);
            po.attn_nw = stage_f32(ly.attn_norm_w);
            po.attn_nb = stage_f32(ly.attn_norm_b);
            po.q_b = stage_f32(ly.q_b);
            po.k_b = stage_f32(ly.k_b);
            po.v_b = stage_f32(ly.v_b);
            po.o_b = stage_f32(ly.o_b);
            po.pb_u = stage_f32(ly.pos_bias_u);
            po.pb_v = stage_f32(ly.pos_bias_v);
            po.conv_nw = stage_f32(ly.conv_norm_w);
            po.conv_nb = stage_f32(ly.conv_norm_b);
            po.pw1_b = stage_f32(ly.conv_pw1_b);
            {
                auto dw_raw = fetch_tensor_as_f32_flat(ly.conv_dw_w);
                auto dw_tm = pack_dw_conv1d_weight_kc_to_time_major(dw_raw.data(), ly.conv_kernel, g.H);
                po.dw_w = stage_blob(dw_tm.data(), dw_tm.size() * sizeof(float));
            }
            po.dw_b = stage_f32(ly.conv_dw_b);
            po.conv_pln_w = stage_f32(ly.conv_post_ln_w);
            po.conv_pln_b = stage_f32(ly.conv_post_ln_b);
            po.pw2_b = stage_f32(ly.conv_pw2_b);
            po.ff2_nw = stage_f32(ly.ffn2.norm_w);
            po.ff2_nb = stage_f32(ly.ffn2.norm_b);
            po.ff2_b1 = stage_f32(ly.ffn2.fc1_b);
            po.ff2_b2 = stage_f32(ly.ffn2.fc2_b);
            po.out_nw = stage_f32(ly.out_norm_w);
            po.out_nb = stage_f32(ly.out_norm_b);
        }

        cw_cur = align_up_sz(static_cast<size_t>(std::max<uint64_t>(cw_cur, 4096ULL)), 4096u);
        plan.conv_w_ion = rt->alloc_ion(static_cast<size_t>(cw_cur));
        for (const auto& b : conv_blobs) {
            plan.conv_w_ion.upload(b.bytes.data(), b.bytes.size(), b.off);
        }

        // 3. Plan activation ION scratch
        const auto& last_st = stem_packed.back();
        const uint64_t stem_flat_elems = static_cast<uint64_t>(last_st.out_h) * last_st.out_c * last_st.out_w;
        const uint32_t p_len = 2u * g.S_kv - 1u;

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        auto alloc_bytes = [&](uint64_t bytes) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(bytes, 4096ULL)), 4096u);
            return off;
        };

        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(g.S) * g.H);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(g.S) * g.H);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(g.S) * g.H);
        const uint64_t off_qkv = alloc_bf16(static_cast<uint64_t>(g.S) * 3u * g.H);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(g.S) * g.H);
        const uint64_t off_k_hm = alloc_bytes(attn_sp.kv_bytes);
        const uint64_t off_v_hm = alloc_bytes(attn_sp.kv_bytes);
        const uint64_t off_p_hm = alloc_bytes(attn_sp.p_bytes);
        const uint64_t off_p_rel_bf = alloc_bf16(static_cast<uint64_t>(p_len) * g.H);
        const uint64_t off_ffn_mid = alloc_bf16(
            static_cast<uint64_t>(g.S) * std::max({max_ffn, 2u * g.H, g.prompt_mid, g.H + g.prompt_dim}));
        const uint64_t off_dw_scratch = alloc_bf16(static_cast<uint64_t>(g.S + max_dw_k) * g.H);
        const uint64_t off_conv_st_cf = g.is_streaming ? alloc_bf16(static_cast<uint64_t>(g.H) * max_dw_k) : 0ULL;
        const uint64_t off_conv_st_tc = g.is_streaming ? alloc_bf16(static_cast<uint64_t>(max_dw_k) * g.H) : 0ULL;
        const uint64_t off_stem_ping = alloc_bf16(max_stem_elems);
        const uint64_t off_stem_pong = alloc_bf16(max_stem_elems);
        const uint64_t off_stem_aux = alloc_bytes(std::max<uint64_t>({max_im2col_bytes, max_dw_scratch_bytes, 4096ULL}));
        const uint64_t off_stem_flat = alloc_bf16(stem_flat_elems);
        const uint64_t off_sub_cf_tmp = (g.is_streaming && max_sub_cf_elems > 0) ? alloc_bf16(max_sub_cf_elems) : 0ULL;
        const uint64_t off_tail_out = alloc_bf16(static_cast<uint64_t>(g.S) * g.out_dim);
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        // 4. Dynamic buffer: stem masks + keep_mask + 2D attention mask [S, S_pad]
        uint64_t dyn_cur = 0;
        plan.off_stage_masks.assign(g.stem_stages.size(), 0ULL);
        for (size_t i = 0; i < g.stem_stages.size(); ++i) {
            if (g.stem_stages[i].time_mask) {
                plan.off_stage_masks[i] = dyn_cur;
                dyn_cur += align_up_sz(static_cast<size_t>(g.stem_stages[i].out_h) * sizeof(float), 4096u);
            }
        }
        if (g.keep_mask) {
            plan.off_keep_mask = dyn_cur;
            dyn_cur += align_up_sz(static_cast<size_t>(g.S) * sizeof(float), 4096u);
        }
        plan.off_attn_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(g.S) * plan.S_pad * sizeof(float), 4096u);
        plan.dyn_ion = rt->alloc_ion(static_cast<size_t>(std::max<uint64_t>(dyn_cur, 4096ULL)));

        // 5. Emit program(s) with 20-bit cmd_id_dep auto-chunking
        constexpr uint32_t kMaxChunkCmds = 350000u;
        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());
        auto flush_chunk = [&]() {
            cmd.finalize();
            plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt->topology());
            next_msg = 0x18u;
            cmd.emit_all_cores_barrier(take_msg());
        };
        auto chunk_exceeds_limit = [&]() {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxChunkCmds ||
                    cmd.core(c).gdma_cmd_count() >= kMaxChunkCmds) {
                    return true;
                }
            }
            return false;
        };

        auto emit_ca_linear = [&](uint32_t M_rows, uint64_t in_off, uint64_t out_off,
                                  const ggml_tensor* w_t, uint64_t bias_conv_off, bool has_bias,
                                  AudioConvAct post_act = AudioConvAct::None) {
            const auto& mat = find_whisper_mat(plan.wslab, wbuf, w_t);
            if (mat.is_dq2) {
                Dq2MatMulConfig mm;
                mm.M = M_rows;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.group_size = mat.group_size;
                mm.weight_bits = mat.weight_bits;
                mm.weight_signed = false;
                mm.sym_zp_bf16 = mat.sym_zp_bf16;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.offset_weight_hi = mat.w_hi_offset;
                mm.tag_scale_zp = mat.weight_tag;
                mm.offset_scale_zp = mat.q_offset;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
                if (has_bias) {
                    BiasAddConfig ba;
                    ba.M = M_rows;
                    ba.N = mat.N_pad;
                    ba.tag_input = kTagActNeuron;
                    ba.offset_input = out_off;
                    ba.tag_bias = kTagAudioConvW;
                    ba.offset_bias = bias_conv_off;
                    ba.tag_output = kTagActNeuron;
                    ba.offset_output = out_off;
                    ba.emit_end_barrier = true;
                    ba.barrier_msg_id = take_msg();
                    emit_bias_add_4core(cmd, ba);
                }
                if (post_act != AudioConvAct::None) {
                    AudioActConfig ac;
                    ac.M = M_rows;
                    ac.N = mat.N_pad;
                    ac.act = post_act;
                    ac.tag_in = kTagActNeuron;
                    ac.tag_out = kTagActNeuron;
                    ac.offset_in = out_off;
                    ac.offset_out = out_off;
                    ac.emit_end_barrier = true;
                    ac.barrier_msg_id = take_msg();
                    emit_audio_act_4core(cmd, ac);
                }
            } else {
                Bf16MatMulConfig mm;
                mm.M = M_rows;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.has_bias = has_bias;
                mm.tag_bias = kTagAudioConvW;
                mm.offset_bias = bias_conv_off;
                mm.post_act = (post_act == AudioConvAct::Silu) ? MatMulPostAct::Silu
                            : (post_act == AudioConvAct::Relu) ? MatMulPostAct::Relu
                            : MatMulPostAct::None;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            }
        };

        auto emit_ln = [&](uint64_t in_off, uint64_t out_off, uint64_t w_off, uint64_t b_off,
                           bool has_b, float eps) {
            LayerNormConfig ln;
            ln.M = g.S;
            ln.hidden = g.H;
            ln.eps = eps;
            ln.has_bias = has_b;
            ln.tag_input = kTagActNeuron;
            ln.offset_input = in_off;
            ln.tag_weight = kTagAudioConvW;
            ln.offset_weight = w_off;
            ln.tag_bias = kTagAudioConvW;
            ln.offset_bias = b_off;
            ln.tag_output = kTagActNeuron;
            ln.offset_output = out_off;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = take_msg();
            emit_layernorm_4core(cmd, ln);
        };

        // 5a. Subsampling Stem (reads g.input directly from kTagStreamState!)
        uint64_t cur_in = off_stem_ping;
        uint64_t cur_out = off_stem_pong;
        if (!g.is_streaming) {
            CastCopy2dConfig cc;
            cc.rows = g.in_frames;
            cc.cols = g.in_feat;
            cc.src_is_f32 = true;
            cc.dst_is_f32 = false;
            cc.tag_in = kTagStreamState;
            cc.offset_in = sbuf->offset_of(g.input);
            cc.tag_out = kTagActNeuron;
            cc.offset_out = cur_in;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = take_msg();
            emit_cast_copy_2d_4core(cmd, cc);
        }

        for (size_t i = 0; i < stem_packed.size(); ++i) {
            const auto& st = g.stem_stages[i];
            const auto& ps = stem_packed[i];
            if (g.is_streaming && !ps.is_pw1x1) {
                // Assemble padded NHWC [pad_h_in, pad_w_in, in_c] into cur_out (for i==0 into cur_in)
                const uint64_t pad_buf = (i == 0) ? cur_in : cur_out;
                const uint32_t pref_rows = g.first_chunk ? 2u : 1u;
                const uint32_t cache_row = g.first_chunk ? 1u : 0u;
                const uint32_t C = ps.in_c;
                // Zero-fill entire padded buffer [pad_h_in * pad_w_in, C]
                {
                    CastCopy2dConfig zc;
                    zc.rows = ps.pad_h_in * ps.pad_w_in;
                    zc.cols = C;
                    zc.zero_fill = true;
                    zc.tag_out = kTagActNeuron;
                    zc.offset_out = pad_buf;
                    zc.emit_end_barrier = true;
                    zc.barrier_msg_id = take_msg();
                    emit_cast_copy_2d_4core(cmd, zc);
                }
                if (i == 0) {
                    // C == 1: sub_cache0 [1, pad_w_in] F32 -> row cache_row
                    {
                        CastCopy2dConfig c0;
                        c0.rows = 1u;
                        c0.cols = ps.pad_w_in;
                        c0.src_is_f32 = true;
                        c0.dst_is_f32 = false;
                        c0.tag_in = kTagStreamState;
                        c0.offset_in = sbuf->offset_of(st.sub_cache_in);
                        c0.tag_out = kTagActNeuron;
                        c0.offset_out = pad_buf + static_cast<uint64_t>(cache_row) * ps.pad_w_in * 2ULL;
                        c0.emit_end_barrier = true;
                        c0.barrier_msg_id = take_msg();
                        emit_cast_copy_2d_4core(cmd, c0);
                    }
                    // g.input [in_frames, in_feat] F32 -> pad_buf[pref_rows.., pad_left..]
                    {
                        CastCopy2dConfig ci;
                        ci.rows = ps.in_h;
                        ci.cols = ps.in_w;
                        ci.src_stride = ps.in_w;
                        ci.dst_stride = ps.pad_w_in;
                        ci.src_is_f32 = true;
                        ci.dst_is_f32 = false;
                        ci.tag_in = kTagStreamState;
                        ci.offset_in = sbuf->offset_of(g.input);
                        ci.tag_out = kTagActNeuron;
                        ci.offset_out = pad_buf +
                            (static_cast<uint64_t>(pref_rows) * ps.pad_w_in + ps.pad_left) * 2ULL;
                        ci.emit_end_barrier = true;
                        ci.barrier_msg_id = take_msg();
                        emit_cast_copy_2d_4core(cmd, ci);
                    }
                    // Write last row of pad_buf -> next_sub_cache0 [1, pad_w_in] F32
                    {
                        CastCopy2dConfig co;
                        co.rows = 1u;
                        co.cols = ps.pad_w_in;
                        co.src_is_f32 = false;
                        co.dst_is_f32 = true;
                        co.tag_in = kTagActNeuron;
                        co.offset_in = pad_buf + static_cast<uint64_t>(ps.pad_h_in - 1u) * ps.pad_w_in * 2ULL;
                        co.tag_out = kTagStreamState;
                        co.offset_out = sbuf->offset_of(st.sub_cache_out);
                        co.emit_end_barrier = true;
                        co.barrier_msg_id = take_msg();
                        emit_cast_copy_2d_4core(cmd, co);
                    }
                } else {
                    // C == 256: sub_cache [C, pad_w_in] F32 -> BF16 -> transpose [pad_w_in, C] into row cache_row
                    {
                        CastCopy2dConfig c0;
                        c0.rows = C;
                        c0.cols = ps.pad_w_in;
                        c0.src_is_f32 = true;
                        c0.dst_is_f32 = false;
                        c0.tag_in = kTagStreamState;
                        c0.offset_in = sbuf->offset_of(st.sub_cache_in);
                        c0.tag_out = kTagActNeuron;
                        c0.offset_out = off_sub_cf_tmp;
                        c0.emit_end_barrier = true;
                        c0.barrier_msg_id = take_msg();
                        emit_cast_copy_2d_4core(cmd, c0);

                        Transpose2dBf16Config tr;
                        tr.rows = C;
                        tr.cols = ps.pad_w_in;
                        tr.tag_input = kTagActNeuron;
                        tr.offset_input = off_sub_cf_tmp;
                        tr.tag_output = kTagActNeuron;
                        tr.offset_output = pad_buf + static_cast<uint64_t>(cache_row) * ps.pad_w_in * C * 2ULL;
                        tr.emit_end_barrier = true;
                        tr.barrier_msg_id = take_msg();
                        emit_transpose_2d_4core(cmd, tr);
                    }
                    // Copy current [in_h, in_w * C] -> pad_buf[pref_rows.., pad_left * C..]
                    {
                        CastCopy2dConfig cp;
                        cp.rows = ps.in_h;
                        cp.cols = ps.in_w * C;
                        cp.src_stride = ps.in_w * C;
                        cp.dst_stride = ps.pad_w_in * C;
                        cp.tag_in = kTagActNeuron;
                        cp.offset_in = cur_in;
                        cp.tag_out = kTagActNeuron;
                        cp.offset_out = pad_buf +
                            (static_cast<uint64_t>(pref_rows) * ps.pad_w_in + ps.pad_left) * C * 2ULL;
                        cp.emit_end_barrier = true;
                        cp.barrier_msg_id = take_msg();
                        emit_cast_copy_2d_4core(cmd, cp);
                    }
                    // Write last row [pad_w_in, C] -> transpose [C, pad_w_in] -> next_sub_cache F32
                    {
                        Transpose2dBf16Config tr;
                        tr.rows = ps.pad_w_in;
                        tr.cols = C;
                        tr.tag_input = kTagActNeuron;
                        tr.offset_input = pad_buf + static_cast<uint64_t>(ps.pad_h_in - 1u) * ps.pad_w_in * C * 2ULL;
                        tr.tag_output = kTagActNeuron;
                        tr.offset_output = off_sub_cf_tmp;
                        tr.emit_end_barrier = true;
                        tr.barrier_msg_id = take_msg();
                        emit_transpose_2d_4core(cmd, tr);

                        CastCopy2dConfig co;
                        co.rows = C;
                        co.cols = ps.pad_w_in;
                        co.src_is_f32 = false;
                        co.dst_is_f32 = true;
                        co.tag_in = kTagActNeuron;
                        co.offset_in = off_sub_cf_tmp;
                        co.tag_out = kTagStreamState;
                        co.offset_out = sbuf->offset_of(st.sub_cache_out);
                        co.emit_end_barrier = true;
                        co.barrier_msg_id = take_msg();
                        emit_cast_copy_2d_4core(cmd, co);
                    }
                    std::swap(cur_in, cur_out);
                }
            }

            if (ps.is_dw) {
                Conv2dDwConfig dc = ps.dw_cfg;
                dc.tag_in = kTagActNeuron;
                dc.tag_out = kTagActNeuron;
                dc.tag_scratch = kTagActNeuron;
                dc.tag_weight = kTagAudioConvW;
                dc.tag_bias = kTagAudioConvW;
                dc.offset_in = cur_in;
                dc.offset_out = cur_out;
                dc.offset_scratch = off_stem_aux;
                dc.offset_weight = ps.w_off;
                dc.offset_bias = ps.b_off;
                dc.emit_end_barrier = true;
                dc.barrier_msg_id = take_msg();
                emit_conv2d_dw_4core(cmd, dc);
            } else if (ps.is_pw1x1) {
                Bf16MatMulConfig mm;
                mm.M = ps.pw_m;
                mm.K = ps.pw_k;
                mm.N = ps.pw_n;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = cur_in;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = cur_out;
                mm.tag_weight = kTagAudioConvW;
                mm.offset_weight = ps.w_off;
                mm.has_bias = ps.has_bias;
                mm.tag_bias = kTagAudioConvW;
                mm.offset_bias = ps.b_off;
                mm.post_act = ps.has_relu ? MatMulPostAct::Relu : MatMulPostAct::None;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            } else {
                Conv2dConfig cc = ps.c2d_cfg;
                cc.tag_in = kTagActNeuron;
                cc.tag_out = kTagActNeuron;
                cc.tag_scratch = kTagActNeuron;
                cc.tag_weight = kTagAudioConvW;
                cc.tag_bias = kTagAudioConvW;
                cc.offset_in = cur_in;
                cc.offset_out = cur_out;
                cc.offset_im2col = off_stem_aux;
                cc.offset_nhwc_out = 0;
                cc.offset_weight = ps.w_off;
                cc.offset_bias = ps.b_off;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = take_msg();
                emit_conv2d_4core(cmd, cc);
            }
            std::swap(cur_in, cur_out);

            if (ps.has_mask) {
                RowScaleMaskConfig rm;
                rm.rows = ps.out_h;
                rm.cols = ps.out_w * ps.out_c;
                rm.tag_in = kTagActNeuron;
                rm.tag_out = kTagActNeuron;
                rm.tag_mask = 10u;
                rm.offset_in = cur_in;
                rm.offset_out = cur_in;
                rm.offset_mask = plan.off_stage_masks[i];
                rm.emit_end_barrier = true;
                rm.barrier_msg_id = take_msg();
                emit_row_scale_mask_4core(cmd, rm);
            }
            if (chunk_exceeds_limit()) flush_chunk();
        }

        // Flatten NHWC [T, F, C] -> [T, C, F] via batched 2D transpose, then Pre-Encoder Linear
        {
            BatchedTranspose2dBf16Config bt;
            bt.batch = last_st.out_h;
            bt.rows = last_st.out_w;
            bt.cols = last_st.out_c;
            bt.tag_in = kTagActNeuron;
            bt.offset_in = cur_in;
            bt.tag_out = kTagActNeuron;
            bt.offset_out = off_stem_flat;
            bt.emit_end_barrier = true;
            bt.barrier_msg_id = take_msg();
            emit_batched_transpose_2d_4core(cmd, bt);
        }
        emit_ca_linear(g.S, off_stem_flat, off_hidden, g.pre_enc_w, off_pre_enc_b, g.pre_enc_b != nullptr);
        if (chunk_exceeds_limit()) flush_chunk();

        // 5b. Conformer Layers
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            const auto& po = lpo[il];

            // FFN 1
            emit_ln(off_hidden, off_norm, po.ff1_nw, po.ff1_nb, ly.ffn1.norm_b != nullptr, ly.ffn1.norm_eps);
            emit_ca_linear(g.S, off_norm, off_ffn_mid, ly.ffn1.fc1_w, po.ff1_b1,
                           ly.ffn1.fc1_b != nullptr, AudioConvAct::Silu);
            emit_ca_linear(g.S, off_ffn_mid, off_proj_tmp, ly.ffn1.fc2_w, po.ff1_b2, ly.ffn1.fc2_b != nullptr);
            {
                ScaledResidualAddConfig ra;
                ra.M = g.S;
                ra.N = g.H;
                ra.scale_a = 1.0f;
                ra.scale_b = ly.ffn1.res_scale;
                ra.tag_a = kTagActNeuron;
                ra.offset_a = off_hidden;
                ra.tag_b = kTagActNeuron;
                ra.offset_b = off_proj_tmp;
                ra.tag_out = kTagActNeuron;
                ra.offset_out = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_scaled_residual_add_4core(cmd, ra);
            }
            emit_ln(off_hidden, off_norm, po.attn_nw, po.attn_nb, ly.attn_norm_b != nullptr, ly.attn_norm_eps);

            // QKV projections (fuse via MultiMatMul when all 3 are DQ2 without bias!)
            const uint64_t sh_bytes = static_cast<uint64_t>(g.S) * g.H * 2ULL;
            const auto& qm = find_whisper_mat(plan.wslab, wbuf, ly.q_w);
            const auto& km = find_whisper_mat(plan.wslab, wbuf, ly.k_w);
            const auto& vm = find_whisper_mat(plan.wslab, wbuf, ly.v_w);
            if (qm.is_dq2 && km.is_dq2 && vm.is_dq2 && !ly.q_b && !ly.k_b && !ly.v_b) {
                Dq2MultiMatMulConfig mm;
                mm.M = g.S;
                mm.K = qm.K;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = off_norm;
                mm.emit_barriers = false;
                auto add_p = [&](const WhisperPackedMat& m, uint64_t dst_off) {
                    Dq2MultiProjSpec pr;
                    pr.N = m.N_pad;
                    pr.group_size = m.group_size;
                    pr.weight_bits = m.weight_bits;
                    pr.weight_signed = false;
                    pr.sym_zp_bf16 = m.sym_zp_bf16;
                    pr.tag_output = kTagActNeuron;
                    pr.offset_output = dst_off;
                    pr.tag_weight = m.weight_tag;
                    pr.offset_weight = m.w_offset;
                    pr.offset_weight_hi = m.w_hi_offset;
                    pr.tag_scale_zp = m.weight_tag;
                    pr.offset_scale_zp = m.q_offset;
                    pr.has_bias = false;
                    mm.projs.push_back(pr);
                };
                add_p(qm, off_qkv);
                add_p(km, off_qkv + sh_bytes);
                add_p(vm, off_qkv + 2ULL * sh_bytes);
                emit_dq2_multi_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            } else {
                emit_ca_linear(g.S, off_norm, off_qkv, ly.q_w, po.q_b, ly.q_b != nullptr);
                emit_ca_linear(g.S, off_norm, off_qkv + sh_bytes, ly.k_w, po.k_b, ly.k_b != nullptr);
                emit_ca_linear(g.S, off_norm, off_qkv + 2ULL * sh_bytes, ly.v_w, po.v_b, ly.v_b != nullptr);
            }

            // Cast layer projected_pos_emb [2*S_kv - 1, H] F32 from kTagStreamState -> off_p_rel_bf BF16 on-chip
            {
                CastCopy2dConfig pc;
                pc.rows = p_len;
                pc.cols = g.H;
                pc.src_is_f32 = true;
                pc.dst_is_f32 = false;
                pc.tag_in = kTagStreamState;
                pc.offset_in = sbuf->offset_of(ly.projected_pos_emb);
                pc.tag_out = kTagActNeuron;
                pc.offset_out = off_p_rel_bf;
                pc.emit_end_barrier = true;
                pc.barrier_msg_id = take_msg();
                emit_cast_copy_2d_4core(cmd, pc);
            }

            // RelPos Self-Attention (2D chunked-limited mask + optional streaming F32 KV prefix)
            {
                RelPosSelfAttnConfig ac;
                ac.S = g.S;
                ac.S_kv = g.S_kv;
                ac.n_heads = g.n_heads;
                ac.head_dim = g.head_dim;
                ac.attn_scale = ly.attn_scale;
                ac.q_row_stride = g.H;
                ac.k_row_stride = g.H;
                ac.v_row_stride = g.H;
                ac.has_pos_bias = (ly.pos_bias_u != nullptr && ly.pos_bias_v != nullptr);
                ac.has_attn_mask_2d = true;
                ac.has_kv_prefix = g.is_streaming;
                ac.write_kv_prefix = g.is_streaming;
                ac.kv_prefix_is_f32 = g.is_streaming;
                ac.tag_act = kTagActNeuron;
                ac.offset_q = off_qkv;
                ac.offset_k = off_qkv + sh_bytes;
                ac.offset_v = off_qkv + 2ULL * sh_bytes;
                ac.tag_p_rel = kTagActNeuron;
                ac.offset_p_rel = off_p_rel_bf;
                ac.offset_k_hm = off_k_hm;
                ac.offset_v_hm = off_v_hm;
                ac.offset_p_hm = off_p_hm;
                ac.offset_out = off_attn_out;
                if (g.is_streaming) {
                    ac.tag_kv_prefix_in = kTagStreamState;
                    ac.tag_kv_prefix_out = kTagStreamState;
                    ac.offset_kv_k_prefix_in = sbuf->offset_of(ly.k_cache_in);
                    ac.offset_kv_v_prefix_in = sbuf->offset_of(ly.v_cache_in);
                    ac.offset_kv_k_prefix_out = sbuf->offset_of(ly.k_cache_out);
                    ac.offset_kv_v_prefix_out = sbuf->offset_of(ly.v_cache_out);
                }
                ac.tag_weights = kTagAudioConvW;
                ac.offset_pos_bias_u = po.pb_u;
                ac.offset_pos_bias_v = po.pb_v;
                ac.tag_dynamic = 10u;
                ac.offset_key_mask = plan.off_attn_mask;
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = take_msg();
                emit_relpos_self_attn_4core(cmd, ac);
            }
            if (!g.is_streaming && g.keep_mask) {
                RowScaleMaskConfig rm;
                rm.rows = g.S;
                rm.cols = g.H;
                rm.tag_in = kTagActNeuron;
                rm.tag_out = kTagActNeuron;
                rm.tag_mask = 10u;
                rm.offset_in = off_attn_out;
                rm.offset_out = off_attn_out;
                rm.offset_mask = plan.off_keep_mask;
                rm.emit_end_barrier = true;
                rm.barrier_msg_id = take_msg();
                emit_row_scale_mask_4core(cmd, rm);
            }
            emit_ca_linear(g.S, off_attn_out, off_proj_tmp, ly.o_w, po.o_b, ly.o_b != nullptr);

            // Fused Residual Add + Conv Pre-LayerNorm
            {
                ResidualLayerNormConfig rln;
                rln.M = g.S;
                rln.hidden = g.H;
                rln.eps = ly.conv_norm_eps;
                rln.has_bias = (ly.conv_norm_b != nullptr);
                rln.tag_a = kTagActNeuron;
                rln.offset_a = off_hidden;
                rln.tag_b = kTagActNeuron;
                rln.offset_b = off_proj_tmp;
                rln.tag_weight = kTagAudioConvW;
                rln.offset_weight = po.conv_nw;
                rln.tag_bias = kTagAudioConvW;
                rln.offset_bias = po.conv_nb;
                rln.tag_hidden_out = kTagActNeuron;
                rln.offset_hidden_out = off_hidden;
                rln.tag_norm_out = kTagActNeuron;
                rln.offset_norm_out = off_norm;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = take_msg();
                emit_residual_layernorm_4core(cmd, rln);
            }

            // Conv Module: PW1 -> [Load conv_cache] -> SplitGLU+KeepMask+CausalDW1D -> [Save conv_cache] -> LayerNorm -> SiLU -> PW2
            emit_ca_linear(g.S, off_norm, off_ffn_mid, ly.conv_pw1_w, po.pw1_b, ly.conv_pw1_b != nullptr);
            if (g.is_streaming) {
                CastCopy2dConfig cc;
                cc.rows = g.H;
                cc.cols = ly.conv_pad_left;
                cc.src_is_f32 = true;
                cc.dst_is_f32 = false;
                cc.tag_in = kTagStreamState;
                cc.offset_in = sbuf->offset_of(ly.conv_cache_in);
                cc.tag_out = kTagActNeuron;
                cc.offset_out = off_conv_st_cf;
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = take_msg();
                emit_cast_copy_2d_4core(cmd, cc);

                Transpose2dBf16Config tr;
                tr.rows = g.H;
                tr.cols = ly.conv_pad_left;
                tr.tag_input = kTagActNeuron;
                tr.offset_input = off_conv_st_cf;
                tr.tag_output = kTagActNeuron;
                tr.offset_output = off_conv_st_tc;
                tr.emit_end_barrier = true;
                tr.barrier_msg_id = take_msg();
                emit_transpose_2d_4core(cmd, tr);
            }
            {
                ConformerDwConvConfig cdc;
                cdc.S = g.S;
                cdc.C = g.H;
                cdc.kernel_size = ly.conv_kernel;
                cdc.pad_left = ly.conv_pad_left;
                cdc.pad_right = ly.conv_pad_right;
                cdc.fused_glu_sigmoid = true;
                cdc.has_dw_bias = (ly.conv_dw_b != nullptr);
                cdc.has_affine = false;
                cdc.post_act = AudioConvAct::None;
                cdc.has_row_mask = (g.keep_mask != nullptr);
                cdc.has_left_state = g.is_streaming;
                cdc.write_left_state = g.is_streaming;
                cdc.tag_in = kTagActNeuron;
                cdc.offset_in = off_ffn_mid;
                cdc.tag_out = kTagActNeuron;
                cdc.offset_out = off_norm;
                cdc.tag_scratch = kTagActNeuron;
                cdc.offset_scratch = off_dw_scratch;
                cdc.tag_dw_w = kTagAudioConvW;
                cdc.offset_dw_w = po.dw_w;
                cdc.tag_params = kTagAudioConvW;
                cdc.offset_dw_b = po.dw_b;
                cdc.tag_state_in = kTagActNeuron;
                cdc.offset_state_in = off_conv_st_tc;
                cdc.tag_state_out = kTagActNeuron;
                cdc.offset_state_out = off_conv_st_tc;
                cdc.tag_row_mask = 10u;
                cdc.offset_row_mask = plan.off_keep_mask;
                cdc.emit_end_barrier = true;
                cdc.barrier_msg_id = take_msg();
                emit_conformer_dw_conv_4core(cmd, cdc);
            }
            if (g.is_streaming) {
                Transpose2dBf16Config tr;
                tr.rows = ly.conv_pad_left;
                tr.cols = g.H;
                tr.tag_input = kTagActNeuron;
                tr.offset_input = off_conv_st_tc;
                tr.tag_output = kTagActNeuron;
                tr.offset_output = off_conv_st_cf;
                tr.emit_end_barrier = true;
                tr.barrier_msg_id = take_msg();
                emit_transpose_2d_4core(cmd, tr);

                CastCopy2dConfig cc;
                cc.rows = g.H;
                cc.cols = ly.conv_pad_left;
                cc.src_is_f32 = false;
                cc.dst_is_f32 = true;
                cc.tag_in = kTagActNeuron;
                cc.offset_in = off_conv_st_cf;
                cc.tag_out = kTagStreamState;
                cc.offset_out = sbuf->offset_of(ly.conv_cache_out);
                cc.emit_end_barrier = true;
                cc.barrier_msg_id = take_msg();
                emit_cast_copy_2d_4core(cmd, cc);
            }
            emit_ln(off_norm, off_norm, po.conv_pln_w, po.conv_pln_b,
                    ly.conv_post_ln_b != nullptr, ly.conv_post_ln_eps);
            {
                AudioActConfig ac;
                ac.M = g.S;
                ac.N = g.H;
                ac.act = AudioConvAct::Silu;
                ac.tag_in = kTagActNeuron;
                ac.tag_out = kTagActNeuron;
                ac.offset_in = off_norm;
                ac.offset_out = off_norm;
                ac.emit_end_barrier = true;
                ac.barrier_msg_id = take_msg();
                emit_audio_act_4core(cmd, ac);
            }
            emit_ca_linear(g.S, off_norm, off_proj_tmp, ly.conv_pw2_w, po.pw2_b, ly.conv_pw2_b != nullptr);

            // Fused Residual Add + FFN2 LayerNorm
            {
                ResidualLayerNormConfig rln;
                rln.M = g.S;
                rln.hidden = g.H;
                rln.eps = ly.ffn2.norm_eps;
                rln.has_bias = (ly.ffn2.norm_b != nullptr);
                rln.tag_a = kTagActNeuron;
                rln.offset_a = off_hidden;
                rln.tag_b = kTagActNeuron;
                rln.offset_b = off_proj_tmp;
                rln.tag_weight = kTagAudioConvW;
                rln.offset_weight = po.ff2_nw;
                rln.tag_bias = kTagAudioConvW;
                rln.offset_bias = po.ff2_nb;
                rln.tag_hidden_out = kTagActNeuron;
                rln.offset_hidden_out = off_hidden;
                rln.tag_norm_out = kTagActNeuron;
                rln.offset_norm_out = off_norm;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = take_msg();
                emit_residual_layernorm_4core(cmd, rln);
            }

            // FFN 2 + Out LayerNorm
            emit_ca_linear(g.S, off_norm, off_ffn_mid, ly.ffn2.fc1_w, po.ff2_b1,
                           ly.ffn2.fc1_b != nullptr, AudioConvAct::Silu);
            emit_ca_linear(g.S, off_ffn_mid, off_proj_tmp, ly.ffn2.fc2_w, po.ff2_b2, ly.ffn2.fc2_b != nullptr);
            {
                ScaledResidualAddConfig ra;
                ra.M = g.S;
                ra.N = g.H;
                ra.scale_a = 1.0f;
                ra.scale_b = ly.ffn2.res_scale;
                ra.tag_a = kTagActNeuron;
                ra.offset_a = off_hidden;
                ra.tag_b = kTagActNeuron;
                ra.offset_b = off_proj_tmp;
                ra.tag_out = kTagActNeuron;
                ra.offset_out = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = take_msg();
                emit_scaled_residual_add_4core(cmd, ra);
            }
            emit_ln(off_hidden, off_hidden, po.out_nw, po.out_nb, ly.out_norm_b != nullptr, ly.out_norm_eps);

            if (il + 1u < g.layers.size() && chunk_exceeds_limit()) {
                flush_chunk();
            }
        }

        // 5c. Prompt Adapter + Encoder Projector Tail -> write directly to g.output (F32 in kTagStreamState)
        {
            const uint32_t cat_dim = g.H + g.prompt_dim;
            CastCopy2dConfig c_x;
            c_x.rows = g.S;
            c_x.cols = g.H;
            c_x.src_stride = g.H;
            c_x.dst_stride = cat_dim;
            c_x.tag_in = kTagActNeuron;
            c_x.offset_in = off_hidden;
            c_x.tag_out = kTagActNeuron;
            c_x.offset_out = off_ffn_mid;
            c_x.emit_end_barrier = true;
            c_x.barrier_msg_id = take_msg();
            emit_cast_copy_2d_4core(cmd, c_x);

            CastCopy2dConfig c_p;
            c_p.rows = g.S;
            c_p.cols = g.prompt_dim;
            c_p.src_stride = g.prompt_dim;
            c_p.dst_stride = cat_dim;
            c_p.src_is_f32 = true;
            c_p.dst_is_f32 = false;
            c_p.tag_in = kTagStreamState;
            c_p.offset_in = sbuf->offset_of(g.prompt);
            c_p.tag_out = kTagActNeuron;
            c_p.offset_out = off_ffn_mid + static_cast<uint64_t>(g.H) * 2ULL;
            c_p.emit_end_barrier = true;
            c_p.barrier_msg_id = take_msg();
            emit_cast_copy_2d_4core(cmd, c_p);
        }
        emit_ca_linear(g.S, off_ffn_mid, off_qkv, g.prompt_l1_w, off_pl1_b,
                       g.prompt_l1_b != nullptr, AudioConvAct::Relu);
        emit_ca_linear(g.S, off_qkv, off_hidden, g.prompt_l2_w, off_pl2_b, g.prompt_l2_b != nullptr);
        emit_ca_linear(g.S, off_hidden, off_tail_out, g.out_proj_w, off_out_proj_b, g.out_proj_b != nullptr);
        {
            CastCopy2dConfig co;
            co.rows = g.S;
            co.cols = g.out_dim;
            co.src_is_f32 = false;
            co.dst_is_f32 = true;
            co.tag_in = kTagActNeuron;
            co.offset_in = off_tail_out;
            co.tag_out = kTagStreamState;
            co.offset_out = sbuf->offset_of(g.output);
            co.emit_end_barrier = true;
            co.barrier_msg_id = take_msg();
            emit_cast_copy_2d_4core(cmd, co);
        }

        cmd.finalize();
        plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        it = extras.conf_plans.emplace(pkey, std::move(plan)).first;
        extras.conf_lru.push_back(pkey);
    }

    auto& plan = it->second;
    const bool mmap = ctx.opt_mmap_ion;

    // Upload only dynamic masks (all heavy tensors stay 100% in ION via kTagStreamState!)
    auto upload_dyn_f32 = [&](uint64_t off, const std::vector<float>& v) {
        const size_t bytes = v.size() * sizeof(float);
        uint8_t* m = mmap ? static_cast<uint8_t*>(plan.dyn_ion.map()) : nullptr;
        if (m) {
            std::memcpy(m + off, v.data(), bytes);
            plan.dyn_ion.flush(static_cast<size_t>(off), bytes);
        } else {
            plan.dyn_ion.upload(v.data(), bytes, static_cast<size_t>(off));
        }
    };
    auto upload_i32_mask = [&](const ggml_tensor* m_t, uint64_t off) {
        const size_t n = static_cast<size_t>(ggml_nelements(m_t));
        std::vector<int32_t> raw(n, 1);
        read_tensor_to_host(m_t, raw.data(), n * sizeof(int32_t));
        std::vector<float> mf(n);
        for (size_t i = 0; i < n; ++i) mf[i] = static_cast<float>(raw[i]);
        upload_dyn_f32(off, mf);
    };
    for (size_t i = 0; i < g.stem_stages.size(); ++i) {
        if (g.stem_stages[i].time_mask) {
            upload_i32_mask(g.stem_stages[i].time_mask, plan.off_stage_masks[i]);
        }
    }
    if (g.keep_mask) {
        upload_i32_mask(g.keep_mask, plan.off_keep_mask);
    }
    {
        auto am_raw = fetch_tensor_as_f32_flat(g.attn_mask_2d);
        std::vector<float> am_pad(static_cast<size_t>(plan.S) * plan.S_pad, -1e9f);
        for (uint32_t q = 0; q < plan.S; ++q) {
            for (uint32_t k = 0; k < plan.S_kv; ++k) {
                const float v = am_raw[static_cast<size_t>(q) * plan.S_kv + k];
                am_pad[static_cast<size_t>(q) * plan.S_pad + k] =
                    (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
            }
        }
        upload_dyn_f32(plan.off_attn_mask, am_pad);
    }

    // Launch compiled chunk(s)
    {
        AsyncScopeGuard async_guard(*rt);
        MultiFullnetRequest& req = ctx.launch_req;
        for (size_t pi = 0; pi < plan.progs.size(); ++pi) {
            req.reset_keep_capacity();
            req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            req.inputs.push_back({plan.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
            req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
            req.inputs.push_back({plan.conv_w_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
            req.inputs.push_back({sbuf->ion.device_addr(), make_tagged_addr(kTagStreamState, 0), 0});
            req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.outputs.push_back({sbuf->ion.device_addr(), make_tagged_addr(kTagStreamState, 0), 0});
            plan.progs[pi].fill_request(req);
            if (pi + 1u < plan.progs.size()) {
                rt->launch_async(req);
            } else {
                rt->launch_sync(req);
            }
            ctx.stats.multi_fullnet_launches++;
        }
        rt->sync_if_inflight();
        async_guard.dismiss();
    }

    // Invalidate any host shadows for outputs written directly into sbuf->ion
    {
        std::lock_guard<std::mutex> slk(sbuf->mu);
        sbuf->invalidate_writes(sbuf->offset_of(g.output), ggml_nbytes(g.output));
        if (g.is_streaming) {
            for (const auto& st : g.stem_stages) {
                if (!st.is_pw1x1 && st.sub_cache_out) {
                    sbuf->invalidate_writes(sbuf->offset_of(st.sub_cache_out), ggml_nbytes(st.sub_cache_out));
                }
            }
            for (const auto& ly : g.layers) {
                sbuf->invalidate_writes(sbuf->offset_of(ly.k_cache_out), ggml_nbytes(ly.k_cache_out));
                sbuf->invalidate_writes(sbuf->offset_of(ly.v_cache_out), ggml_nbytes(ly.v_cache_out));
                sbuf->invalidate_writes(sbuf->offset_of(ly.conv_cache_out), ggml_nbytes(ly.conv_cache_out));
            }
        }
    }

    if (ctx.debug) {
        std::fprintf(stderr,
                     "[cv84x6-audio] FUSED CacheAwareRelPosConformer: stream=%d first=%d layers=%zu S=%u S_kv=%u H=%u chunks=%zu\n",
                     g.is_streaming ? 1 : 0, g.first_chunk ? 1 : 0, g.layers.size(),
                     g.S, g.S_kv, g.H, plan.progs.size());
    }
    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ----------------------------------------------------------------------------
// 1-Launch RNN-T Joint Graph: ADD(a, b) -> ReLU -> Linear(W, bias_opt)
// ----------------------------------------------------------------------------
bool try_execute_audio_rnnt_joint(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes < 3 || n_nodes > 12) return false;

    const ggml_tensor* out_t = ggml_graph_node(cgraph, n_nodes - 1);
    if (!out_t || out_t->type != GGML_TYPE_F32 || out_t->ne[1] != 1 || out_t->ne[2] != 1 || out_t->ne[3] != 1) {
        return false;
    }
    const ggml_tensor* act_out = nullptr;
    const ggml_tensor* w_t = nullptr;
    const ggml_tensor* b_t = nullptr;
    if (!ca_match_linear(out_t, act_out, w_t, b_t)) return false;
    const ggml_tensor* add_node = nullptr;
    if (!ca_match_unary(act_out, GGML_UNARY_OP_RELU, add_node)) return false;
    add_node = ca_strip_reshape(add_node);
    if (!add_node || add_node->op != GGML_OP_ADD || !add_node->src[0] || !add_node->src[1]) return false;
    const ggml_tensor* in_a = ca_strip_reshape(add_node->src[0]);
    const ggml_tensor* in_b = ca_strip_reshape(add_node->src[1]);
    if (!ca_is_leaf(in_a) || !ca_is_leaf(in_b) ||
        in_a->type != GGML_TYPE_F32 || in_b->type != GGML_TYPE_F32 ||
        in_a->ne[0] != in_b->ne[0] || in_a->ne[1] != 1 || in_b->ne[1] != 1) {
        return false;
    }
    const uint32_t K = static_cast<uint32_t>(w_t->ne[0]);
    const uint32_t N = static_cast<uint32_t>(w_t->ne[1]);
    if (K == 0 || (K % 16u) != 0 || N < 64u || static_cast<uint32_t>(in_a->ne[0]) != K) return false;

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;
    BufferContext* wbuf = find_buffer(w_t->buffer);
    if (!wbuf || !wbuf->ion.valid()) return false;

    const uint32_t N_pad = align_up_u32(N, 16u);
    uint64_t pkey = 0x9e3779b97f4a7c15ULL;
    pkey = mix_hash(pkey, wbuf->base_addr);
    pkey = mix_hash(pkey, wbuf->offset_of(w_t));
    pkey = mix_hash(pkey, b_t ? reinterpret_cast<uintptr_t>(b_t->data) : 0ULL);
    pkey = mix_hash(pkey, (static_cast<uint64_t>(K) << 32) | N_pad);
    pkey = mix_hash(pkey, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());

    auto& extras = get_ca_extras_state(ctx);
    std::lock_guard<std::mutex> elk(extras.mu);
    auto it = extras.joint_plans.find(pkey);
    if (it == extras.joint_plans.end()) {
        if (extras.joint_plans.size() >= CaExtrasState::kMaxRnntPlans && !extras.joint_lru.empty()) {
            rt->sync_if_inflight();
            extras.joint_plans.erase(extras.joint_lru.front());
            extras.joint_lru.pop_front();
        }
        RnntJointPlan plan;
        plan.key = pkey;
        plan.K = K;
        plan.N = N;
        plan.N_pad = N_pad;
        plan.tracked_buffers.push_back(w_t->buffer);
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs = {{w_t, N_pad}};
        if (!build_whisper_weight_slab(*rt, w_t->buffer, wbuf, wreqs, pkey, plan.wslab)) return false;

        if (b_t) {
            auto bf = fetch_tensor_as_f32_flat(b_t);
            std::vector<float> bpad(N_pad, 0.0f);
            std::memcpy(bpad.data(), bf.data(), std::min(bf.size(), bpad.size()) * sizeof(float));
            plan.aux_ion = rt->alloc_ion(align_up_sz(bpad.size() * sizeof(float), 4096u));
            plan.aux_ion.upload(bpad.data(), bpad.size() * sizeof(float), 0);
        } else {
            plan.aux_ion = rt->alloc_ion(4096u);
        }
        plan.off_in = 0;
        plan.off_out = align_up_sz(static_cast<size_t>(K) * 2u, 4096u);
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(plan.off_out + align_up_sz(static_cast<size_t>(N_pad) * 2u, 4096u)));

        const auto& mat = find_whisper_mat(plan.wslab, wbuf, w_t, N_pad);
        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18u);
        if (mat.is_dq2) {
            Dq2MatMulConfig mm;
            mm.M = 1u;
            mm.K = mat.K;
            mm.N = mat.N_pad;
            mm.group_size = mat.group_size;
            mm.weight_bits = mat.weight_bits;
            mm.weight_signed = false;
            mm.sym_zp_bf16 = mat.sym_zp_bf16;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = plan.off_in;
            mm.tag_output = kTagActNeuron;
            mm.offset_output = plan.off_out;
            mm.tag_weight = mat.weight_tag;
            mm.offset_weight = mat.w_offset;
            mm.offset_weight_hi = mat.w_hi_offset;
            mm.tag_scale_zp = mat.weight_tag;
            mm.offset_scale_zp = mat.q_offset;
            mm.emit_barriers = false;
            emit_dq2_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x19u);
            if (b_t) {
                BiasAddConfig ba;
                ba.M = 1u;
                ba.N = mat.N_pad;
                ba.tag_input = kTagActNeuron;
                ba.offset_input = plan.off_out;
                ba.tag_bias = kTagAudioConvW;
                ba.offset_bias = 0;
                ba.tag_output = kTagActNeuron;
                ba.offset_output = plan.off_out;
                ba.emit_end_barrier = true;
                ba.barrier_msg_id = 0x1Au;
                emit_bias_add_4core(cmd, ba);
            }
        } else {
            Bf16MatMulConfig mm;
            mm.M = 1u;
            mm.K = mat.K;
            mm.N = mat.N_pad;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = plan.off_in;
            mm.tag_output = kTagActNeuron;
            mm.offset_output = plan.off_out;
            mm.tag_weight = mat.weight_tag;
            mm.offset_weight = mat.w_offset;
            mm.has_bias = (b_t != nullptr);
            mm.tag_bias = kTagAudioConvW;
            mm.offset_bias = 0;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x19u);
        }
        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = extras.joint_plans.emplace(pkey, std::move(plan)).first;
        extras.joint_lru.push_back(pkey);
    }

    auto& plan = it->second;
    const bool mmap = ctx.opt_mmap_ion;
    auto va = fetch_tensor_as_f32_flat(in_a);
    auto vb = fetch_tensor_as_f32_flat(in_b);
    std::vector<uint16_t> in_bf(K);
    for (uint32_t i = 0; i < K; ++i) {
        const float s = va[i] + vb[i];
        in_bf[i] = f32_to_bf16(s > 0.0f ? s : 0.0f);
    }
    upload_bf16_slice(plan.act_ion, plan.off_in, in_bf.data(), K, mmap);

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    if (plan.wslab.ion.valid()) {
        req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    }
    req.inputs.push_back({plan.aux_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
    req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    std::vector<float> out_f32(N);
    download_bf16_as_f32_slice(plan.act_ion, plan.off_out, out_f32.data(), N, mmap);
    store_f32_to_tensor(out_t, out_f32);

    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

// ----------------------------------------------------------------------------
// 1-Launch RNN-T Predictor + Joint Graph:
//   GET_ROWS(emb, tok) -> N x LSTMCell(h_in, c_in) -> Linear(dec_proj)[dec_cache]
//   -> ADD(enc_frame, dec_cache) -> ReLU -> Linear(joint_head)[logits]
// Preserves both dec_cache and logits even when upstream gallocr aliases their
// backing allocation at the same offset with different sizes.
// ----------------------------------------------------------------------------
struct MatchedRnntLstmLayer {
    const ggml_tensor* h_in = nullptr;
    const ggml_tensor* c_in = nullptr;
    const ggml_tensor* h_out = nullptr;
    const ggml_tensor* c_out = nullptr;
    const ggml_tensor* w_ih = nullptr;
    const ggml_tensor* b_ih = nullptr;
    const ggml_tensor* w_hh = nullptr;
    const ggml_tensor* b_hh = nullptr;
};

bool try_execute_audio_rnnt_predictor_joint(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes < 20 || n_nodes > 256) return false;

    // Locate logits output: Linear(joint_head) <- ReLU <- ADD(enc_frame, dec_cache_out)
    const ggml_tensor* logits_out = nullptr;
    const ggml_tensor* joint_w = nullptr;
    const ggml_tensor* joint_b = nullptr;
    const ggml_tensor* enc_frame = nullptr;
    const ggml_tensor* dec_cache_out = nullptr;
    const ggml_tensor* dec_proj_w = nullptr;
    const ggml_tensor* dec_proj_b = nullptr;
    const ggml_tensor* lstm_top = nullptr;

    for (int ni = n_nodes - 1; ni >= 0; --ni) {
        const ggml_tensor* cand = ggml_graph_node(cgraph, ni);
        if (!cand || cand->type != GGML_TYPE_F32 || cand->ne[1] != 1 || cand->ne[2] != 1 || cand->ne[3] != 1) {
            continue;
        }
        const ggml_tensor* act_out = nullptr;
        const ggml_tensor* jw = nullptr;
        const ggml_tensor* jb = nullptr;
        if (!ca_match_linear(cand, act_out, jw, jb)) continue;
        const ggml_tensor* add_n = nullptr;
        if (!ca_match_unary(act_out, GGML_UNARY_OP_RELU, add_n)) continue;
        add_n = ca_strip_reshape(add_n);
        if (!add_n || add_n->op != GGML_OP_ADD || !add_n->src[0] || !add_n->src[1]) continue;
        const ggml_tensor* a = add_n->src[0];
        const ggml_tensor* b = add_n->src[1];
        const ggml_tensor* enc_c = nullptr;
        const ggml_tensor* dec_c = nullptr;
        if (ca_is_leaf(ca_strip_reshape(a)) && !ca_is_leaf(ca_strip_reshape(b))) {
            enc_c = ca_strip_reshape(a);
            dec_c = b;
        } else if (ca_is_leaf(ca_strip_reshape(b)) && !ca_is_leaf(ca_strip_reshape(a))) {
            enc_c = ca_strip_reshape(b);
            dec_c = a;
        } else {
            continue;
        }
        const ggml_tensor* top = nullptr;
        const ggml_tensor* dpw = nullptr;
        const ggml_tensor* dpb = nullptr;
        if (!ca_match_linear(dec_c, top, dpw, dpb)) continue;
        logits_out = cand;
        joint_w = jw;
        joint_b = jb;
        enc_frame = enc_c;
        dec_cache_out = dec_c;
        dec_proj_w = dpw;
        dec_proj_b = dpb;
        lstm_top = top;
        break;
    }
    if (!logits_out || !lstm_top) return false;

    const uint32_t D = static_cast<uint32_t>(dec_proj_w->ne[0]);
    const uint32_t V = static_cast<uint32_t>(joint_w->ne[1]);
    if (D == 0 || (D % 16u) != 0 || V < 64u ||
        static_cast<uint32_t>(dec_proj_w->ne[1]) != D ||
        static_cast<uint32_t>(joint_w->ne[0]) != D ||
        static_cast<uint32_t>(enc_frame->ne[0]) != D) {
        return false;
    }

    // Trace N LSTMCell layers backwards from lstm_top
    std::vector<MatchedRnntLstmLayer> rev_layers;
    const ggml_tensor* cur = lstm_top;
    while (cur && cur->op == GGML_OP_MUL && cur->src[0] && cur->src[1]) {
        MatchedRnntLstmLayer ly;
        ly.h_out = cur;
        const ggml_tensor* o_sig = cur->src[0];
        const ggml_tensor* c_tanh = cur->src[1];
        const ggml_tensor* o_slice = nullptr;
        const ggml_tensor* c_out = nullptr;
        if (!ca_match_unary(o_sig, GGML_UNARY_OP_SIGMOID, o_slice) ||
            !ca_match_unary(c_tanh, GGML_UNARY_OP_TANH, c_out)) {
            std::swap(o_sig, c_tanh);
            if (!ca_match_unary(o_sig, GGML_UNARY_OP_SIGMOID, o_slice) ||
                !ca_match_unary(c_tanh, GGML_UNARY_OP_TANH, c_out)) {
                break;
            }
        }
        ly.c_out = c_out;
        const ggml_tensor* c_add = ca_strip_reshape(c_out);
        if (!c_add || c_add->op != GGML_OP_ADD || !c_add->src[0] || !c_add->src[1]) return false;
        const ggml_tensor* m0 = ca_strip_reshape(c_add->src[0]);
        const ggml_tensor* m1 = ca_strip_reshape(c_add->src[1]);
        if (!m0 || m0->op != GGML_OP_MUL || !m1 || m1->op != GGML_OP_MUL) return false;

        // One MUL is (forget_gate * cell_in), the other is (input_gate * candidate_tanh)
        auto match_fc = [&](const ggml_tensor* m, const ggml_tensor*& f_sl, const ggml_tensor*& c_in) -> bool {
            const ggml_tensor* s0 = m->src[0];
            const ggml_tensor* s1 = m->src[1];
            if (ca_match_unary(s0, GGML_UNARY_OP_SIGMOID, f_sl) && ca_is_leaf(ca_strip_reshape(s1))) {
                c_in = ca_strip_reshape(s1);
                return true;
            }
            if (ca_match_unary(s1, GGML_UNARY_OP_SIGMOID, f_sl) && ca_is_leaf(ca_strip_reshape(s0))) {
                c_in = ca_strip_reshape(s0);
                return true;
            }
            return false;
        };
        auto match_ig = [&](const ggml_tensor* m, const ggml_tensor*& i_sl, const ggml_tensor*& g_sl) -> bool {
            if (ca_match_unary(m->src[0], GGML_UNARY_OP_SIGMOID, i_sl) &&
                ca_match_unary(m->src[1], GGML_UNARY_OP_TANH, g_sl)) {
                return true;
            }
            if (ca_match_unary(m->src[1], GGML_UNARY_OP_SIGMOID, i_sl) &&
                ca_match_unary(m->src[0], GGML_UNARY_OP_TANH, g_sl)) {
                return true;
            }
            return false;
        };
        const ggml_tensor* f_slice = nullptr;
        const ggml_tensor* i_slice = nullptr;
        const ggml_tensor* g_slice = nullptr;
        if (match_fc(m0, f_slice, ly.c_in) && match_ig(m1, i_slice, g_slice)) {
        } else if (match_fc(m1, f_slice, ly.c_in) && match_ig(m0, i_slice, g_slice)) {
        } else {
            return false;
        }
        const ggml_tensor* gates = ca_strip_views(o_slice, true);
        if (!gates || gates != ca_strip_views(f_slice, true) ||
            gates != ca_strip_views(i_slice, true) || gates != ca_strip_views(g_slice, true) ||
            gates->op != GGML_OP_ADD || !gates->src[0] || !gates->src[1]) {
            return false;
        }
        // Check gate slice offsets match standard (i=0, f=D, g=2D, o=3D)
        auto slice_off = [](const ggml_tensor* sl) -> size_t {
            if (sl && sl->op == GGML_OP_CONT && sl->src[0]) sl = sl->src[0];
            return (sl && sl->op == GGML_OP_VIEW) ? sl->view_offs : static_cast<size_t>(-1);
        };
        const size_t d_bytes = static_cast<size_t>(D) * sizeof(float);
        if (slice_off(i_slice) != 0 || slice_off(f_slice) != d_bytes ||
            slice_off(g_slice) != 2u * d_bytes || slice_off(o_slice) != 3u * d_bytes) {
            return false;
        }

        const ggml_tensor* x0 = nullptr;
        const ggml_tensor* w0 = nullptr;
        const ggml_tensor* b0 = nullptr;
        const ggml_tensor* x1 = nullptr;
        const ggml_tensor* w1 = nullptr;
        const ggml_tensor* b1 = nullptr;
        if (!ca_match_linear(gates->src[0], x0, w0, b0) || !ca_match_linear(gates->src[1], x1, w1, b1)) {
            return false;
        }
        // Leaf input is h_in (weight_hh); non-leaf input is x_prev (weight_ih)
        const ggml_tensor* prev_x = nullptr;
        if (ca_is_leaf(x1) && !ca_is_leaf(x0)) {
            ly.h_in = x1;
            ly.w_hh = w1;
            ly.b_hh = b1;
            ly.w_ih = w0;
            ly.b_ih = b0;
            prev_x = x0;
        } else if (ca_is_leaf(x0) && !ca_is_leaf(x1)) {
            ly.h_in = x0;
            ly.w_hh = w0;
            ly.b_hh = b0;
            ly.w_ih = w1;
            ly.b_ih = b1;
            prev_x = x1;
        } else {
            return false;
        }
        if (ly.w_ih->ne[0] != static_cast<int64_t>(D) || ly.w_ih->ne[1] != static_cast<int64_t>(4u * D) ||
            ly.w_hh->ne[0] != static_cast<int64_t>(D) || ly.w_hh->ne[1] != static_cast<int64_t>(4u * D)) {
            return false;
        }
        rev_layers.push_back(ly);
        cur = ca_strip_reshape(prev_x);
    }
    if (rev_layers.empty() || !cur || cur->op != GGML_OP_GET_ROWS || !cur->src[0] || !cur->src[1]) {
        return false;
    }
    const ggml_tensor* emb_w = cur->src[0];
    const ggml_tensor* tok_id = ca_strip_reshape(cur->src[1]);
    if (!ca_is_leaf(emb_w) || !ca_is_leaf(tok_id) || tok_id->type != GGML_TYPE_I32 ||
        ggml_nelements(tok_id) != 1 || emb_w->ne[0] != static_cast<int64_t>(D)) {
        return false;
    }
    std::vector<MatchedRnntLstmLayer> layers(rev_layers.rbegin(), rev_layers.rend());

    BareRuntime* rt = ctx.dev_ctx ? ctx.dev_ctx->ensure_runtime() : nullptr;
    if (!rt) return false;
    ggml_backend_buffer_t w_ggml_buf = joint_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf || !wbuf->ion.valid()) return false;
    if (dec_proj_w->buffer != w_ggml_buf) return false;
    for (const auto& ly : layers) {
        if (ly.w_ih->buffer != w_ggml_buf || ly.w_hh->buffer != w_ggml_buf) return false;
    }

    const uint32_t V_pad = align_up_u32(V, 16u);
    uint64_t pkey = 0x243f6a8885a308d3ULL;
    pkey = mix_hash(pkey, wbuf->base_addr);
    pkey = mix_hash(pkey, wbuf->offset_of(joint_w));
    pkey = mix_hash(pkey, wbuf->offset_of(dec_proj_w));
    pkey = mix_hash(pkey, (static_cast<uint64_t>(D) << 32) | V_pad);
    pkey = mix_hash(pkey, layers.size());
    pkey = mix_hash(pkey, (static_cast<uint64_t>(rt->num_cores()) << 8) | rt->core_start());
    for (const auto& ly : layers) {
        pkey = mix_hash(pkey, wbuf->offset_of(ly.w_ih));
        pkey = mix_hash(pkey, wbuf->offset_of(ly.w_hh));
    }

    auto& extras = get_ca_extras_state(ctx);
    std::lock_guard<std::mutex> elk(extras.mu);
    auto it = extras.pred_plans.find(pkey);
    if (it == extras.pred_plans.end()) {
        if (extras.pred_plans.size() >= CaExtrasState::kMaxRnntPlans && !extras.pred_lru.empty()) {
            rt->sync_if_inflight();
            extras.pred_plans.erase(extras.pred_lru.front());
            extras.pred_lru.pop_front();
        }
        RnntPredJointPlan plan;
        plan.key = pkey;
        plan.D = D;
        plan.V = V;
        plan.V_pad = V_pad;
        plan.n_layers = static_cast<uint32_t>(layers.size());
        plan.tracked_buffers.push_back(w_ggml_buf);

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        for (const auto& ly : layers) {
            wreqs.push_back({ly.w_ih, 0u});
            wreqs.push_back({ly.w_hh, 0u});
        }
        wreqs.push_back({dec_proj_w, 0u});
        wreqs.push_back({joint_w, V_pad});
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) return false;

        // Pack combined biases (b_ih + b_hh) per layer + dec_proj_b + joint_b into aux_ion
        struct Blob { uint64_t off = 0; std::vector<uint8_t> bytes; };
        std::vector<Blob> blobs;
        uint64_t aux_cur = 0;
        auto stage_f32_vec = [&](const std::vector<float>& v) -> uint64_t {
            aux_cur = align_up_sz(static_cast<size_t>(aux_cur), 256u);
            const uint64_t off = aux_cur;
            const size_t nbytes = v.size() * sizeof(float);
            Blob b;
            b.off = off;
            b.bytes.resize(nbytes);
            std::memcpy(b.bytes.data(), v.data(), nbytes);
            blobs.push_back(std::move(b));
            aux_cur += nbytes;
            return off;
        };
        std::vector<uint64_t> off_lstm_b(layers.size(), 0ULL);
        for (size_t il = 0; il < layers.size(); ++il) {
            std::vector<float> comb(4u * D, 0.0f);
            if (layers[il].b_ih) {
                auto v = fetch_tensor_as_f32_flat(layers[il].b_ih);
                for (size_t i = 0; i < comb.size() && i < v.size(); ++i) comb[i] += v[i];
            }
            if (layers[il].b_hh) {
                auto v = fetch_tensor_as_f32_flat(layers[il].b_hh);
                for (size_t i = 0; i < comb.size() && i < v.size(); ++i) comb[i] += v[i];
            }
            off_lstm_b[il] = stage_f32_vec(comb);
        }
        uint64_t off_dec_b = 0;
        if (dec_proj_b) off_dec_b = stage_f32_vec(fetch_tensor_as_f32_flat(dec_proj_b));
        uint64_t off_joint_b = 0;
        if (joint_b) {
            auto jb = fetch_tensor_as_f32_flat(joint_b);
            std::vector<float> jpad(V_pad, 0.0f);
            std::memcpy(jpad.data(), jb.data(), std::min(jb.size(), jpad.size()) * sizeof(float));
            off_joint_b = stage_f32_vec(jpad);
        }
        plan.aux_ion = rt->alloc_ion(align_up_sz(static_cast<size_t>(std::max<uint64_t>(aux_cur, 4096ULL)), 4096u));
        for (const auto& b : blobs) plan.aux_ion.upload(b.bytes.data(), b.bytes.size(), b.off);

        // Activation scratch layout
        uint64_t act_cur = 0;
        auto alloc_bf = [&](uint32_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(elems) * 2u, 4096u);
            return off;
        };
        plan.off_emb = alloc_bf(D);
        plan.off_enc = alloc_bf(D);
        plan.off_h.resize(layers.size());
        plan.off_c.resize(layers.size());
        for (size_t il = 0; il < layers.size(); ++il) {
            plan.off_h[il] = alloc_bf(D);
            plan.off_c[il] = alloc_bf(D);
        }
        const uint64_t off_proj_x = alloc_bf(4u * D);
        const uint64_t off_x_cur = alloc_bf(D);
        plan.off_dec_cache = alloc_bf(D);
        const uint64_t off_joint = alloc_bf(D);
        plan.off_logits = alloc_bf(V_pad);
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18u);

        uint16_t next_msg = 0x19u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };
        auto emit_p_lin = [&](uint64_t in_off, uint64_t out_off, const WhisperPackedMat& mat,
                              uint64_t b_off, bool has_b) {
            if (mat.is_dq2) {
                Dq2MatMulConfig mm;
                mm.M = 1u;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.group_size = mat.group_size;
                mm.weight_bits = mat.weight_bits;
                mm.weight_signed = false;
                mm.sym_zp_bf16 = mat.sym_zp_bf16;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.offset_weight_hi = mat.w_hi_offset;
                mm.tag_scale_zp = mat.weight_tag;
                mm.offset_scale_zp = mat.q_offset;
                mm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
                if (has_b) {
                    BiasAddConfig ba;
                    ba.M = 1u;
                    ba.N = mat.N_pad;
                    ba.tag_input = kTagActNeuron;
                    ba.offset_input = out_off;
                    ba.tag_bias = kTagAudioConvW;
                    ba.offset_bias = b_off;
                    ba.tag_output = kTagActNeuron;
                    ba.offset_output = out_off;
                    ba.emit_end_barrier = true;
                    ba.barrier_msg_id = take_msg();
                    emit_bias_add_4core(cmd, ba);
                }
            } else {
                Bf16MatMulConfig mm;
                mm.M = 1u;
                mm.K = mat.K;
                mm.N = mat.N_pad;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = in_off;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = out_off;
                mm.tag_weight = mat.weight_tag;
                mm.offset_weight = mat.w_offset;
                mm.has_bias = has_b;
                mm.tag_bias = kTagAudioConvW;
                mm.offset_bias = b_off;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(take_msg());
            }
        };

        uint64_t x_in_off = plan.off_emb;
        for (size_t il = 0; il < layers.size(); ++il) {
            const auto& w_ih_m = find_whisper_mat(plan.wslab, wbuf, layers[il].w_ih);
            const auto& w_hh_m = find_whisper_mat(plan.wslab, wbuf, layers[il].w_hh);
            if (w_hh_m.is_dq2) return false;
            emit_p_lin(x_in_off, off_proj_x, w_ih_m, off_lstm_b[il], true);

            LstmSeqBf16Config lc;
            lc.T = 1u;
            lc.H = D;
            lc.tag_act = kTagActNeuron;
            lc.tag_weight = w_hh_m.weight_tag;
            lc.offset_proj_x = off_proj_x;
            lc.offset_w_hh = w_hh_m.w_offset;
            lc.offset_h_state = plan.off_h[il];
            lc.offset_c_state = plan.off_c[il];
            lc.offset_out_seq = off_x_cur;
            lc.emit_end_barrier = true;
            lc.barrier_msg_id = take_msg();
            emit_lstm_seq_bf16_4core(cmd, lc);
            x_in_off = off_x_cur;
        }

        emit_p_lin(x_in_off, plan.off_dec_cache,
                   find_whisper_mat(plan.wslab, wbuf, dec_proj_w), off_dec_b, dec_proj_b != nullptr);
        {
            ResidualAddConfig ra;
            ra.M = 1u;
            ra.hidden = D;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = plan.off_enc;
            ra.tag_b = kTagActNeuron;
            ra.offset_b = plan.off_dec_cache;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = off_joint;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = take_msg();
            emit_residual_add_4core(cmd, ra);

            AudioActConfig ac;
            ac.M = 1u;
            ac.N = D;
            ac.act = AudioConvAct::Relu;
            ac.tag_in = kTagActNeuron;
            ac.tag_out = kTagActNeuron;
            ac.offset_in = off_joint;
            ac.offset_out = off_joint;
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = take_msg();
            emit_audio_act_4core(cmd, ac);
        }
        emit_p_lin(off_joint, plan.off_logits,
                   find_whisper_mat(plan.wslab, wbuf, joint_w, V_pad), off_joint_b, joint_b != nullptr);

        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = extras.pred_plans.emplace(pkey, std::move(plan)).first;
        extras.pred_lru.push_back(pkey);
    }

    auto& plan = it->second;
    const bool mmap = ctx.opt_mmap_ion;

    // 1. Fetch single embedding row for tok_id
    int32_t tok = 0;
    read_tensor_to_host(tok_id, &tok, sizeof(tok));
    if (tok < 0 || tok >= emb_w->ne[1]) return false;
    std::vector<float> emb_f32(D, 0.0f);
    {
        const size_t row_bytes = emb_w->nb[1];
        std::vector<uint8_t> raw(row_bytes);
        if (emb_w->buffer == nullptr || ggml_backend_buffer_is_host(emb_w->buffer)) {
            std::memcpy(raw.data(), static_cast<const uint8_t*>(emb_w->data) + static_cast<size_t>(tok) * row_bytes, row_bytes);
        } else if (auto* eb = find_buffer(emb_w->buffer)) {
            eb->read_raw(eb->offset_of(emb_w) + static_cast<uint64_t>(tok) * row_bytes, raw.data(), row_bytes);
        } else {
            ggml_backend_tensor_get(emb_w, raw.data(), static_cast<size_t>(tok) * row_bytes, row_bytes);
        }
        if (emb_w->type == GGML_TYPE_F32) {
            std::memcpy(emb_f32.data(), raw.data(), static_cast<size_t>(D) * sizeof(float));
        } else if (emb_w->type == GGML_TYPE_F16) {
            const auto* p16 = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint32_t i = 0; i < D; ++i) emb_f32[i] = ggml_fp16_to_fp32(p16[i]);
        } else if (emb_w->type == GGML_TYPE_BF16) {
            bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(raw.data()), emb_f32.data(), D);
        } else {
            return false;
        }
    }

    // 2. Upload emb, enc_frame, and LSTM states
    upload_f32_as_bf16_slice(plan.act_ion, plan.off_emb, emb_f32.data(), D, mmap);
    {
        auto ef = fetch_tensor_as_f32_flat(enc_frame);
        upload_f32_as_bf16_slice(plan.act_ion, plan.off_enc, ef.data(), D, mmap);
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        auto hi = fetch_tensor_as_f32_flat(layers[il].h_in);
        auto ci = fetch_tensor_as_f32_flat(layers[il].c_in);
        upload_f32_as_bf16_slice(plan.act_ion, plan.off_h[il], hi.data(), D, mmap);
        upload_f32_as_bf16_slice(plan.act_ion, plan.off_c[il], ci.data(), D, mmap);
    }

    // 3. Single NPU Launch
    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    if (plan.wslab.ion.valid()) {
        req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    }
    req.inputs.push_back({plan.aux_ion.device_addr(), make_tagged_addr(kTagAudioConvW, 0), 0});
    req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    // 4. Download outputs and store (disambiguating aliased dec_cache_out / logits_out cleanly!)
    std::vector<float> tmp_d(D);
    for (size_t il = 0; il < layers.size(); ++il) {
        download_bf16_as_f32_slice(plan.act_ion, plan.off_h[il], tmp_d.data(), D, mmap);
        store_f32_to_tensor(layers[il].h_out, tmp_d);
        download_bf16_as_f32_slice(plan.act_ion, plan.off_c[il], tmp_d.data(), D, mmap);
        store_f32_to_tensor(layers[il].c_out, tmp_d);
    }

    std::vector<float> dec_f32(D);
    std::vector<float> logits_f32(V);
    download_bf16_as_f32_slice(plan.act_ion, plan.off_dec_cache, dec_f32.data(), D, mmap);
    download_bf16_as_f32_slice(plan.act_ion, plan.off_logits, logits_f32.data(), V, mmap);

    BufferContext* dbuf = (dec_cache_out->buffer && !ggml_backend_buffer_is_host(dec_cache_out->buffer))
                              ? find_buffer(dec_cache_out->buffer)
                              : nullptr;
    BufferContext* lbuf = (logits_out->buffer && !ggml_backend_buffer_is_host(logits_out->buffer))
                              ? find_buffer(logits_out->buffer)
                              : nullptr;
    const size_t dec_bytes = static_cast<size_t>(D) * sizeof(float);
    const size_t logits_bytes = static_cast<size_t>(V) * sizeof(float);
    if (dbuf && dbuf == lbuf && dbuf->offset_of(dec_cache_out) == lbuf->offset_of(logits_out) &&
        dec_bytes < logits_bytes) {
        const uint64_t off = lbuf->offset_of(logits_out);
        lbuf->write_raw(off, logits_f32.data(), logits_bytes);
        dbuf->record_write(off, dec_f32.data(), dec_bytes, /*keep_shadow=*/true);
    } else {
        store_f32_to_tensor(dec_cache_out, dec_f32);
        store_f32_to_tensor(logits_out, logits_f32);
    }

    ctx.stats.llm_fused_calls++;
    out_status = GGML_STATUS_SUCCESS;
    return true;
}

} // namespace

void register_conformer_state(ConformerBackendState* state) {
    if (!state) return;
    auto& reg = live_conformer_states();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.live.insert(state);
}

void unregister_conformer_state(ConformerBackendState* state) {
    if (!state) return;
    ca_extras_on_unregister(state);
    auto& reg = live_conformer_states();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.live.erase(state);
}

void audio_npu_on_buffer_freed(ggml_backend_buffer_t buffer) {
    if (!buffer) return;
    ca_extras_on_buffer_freed(buffer);
    auto& reg = live_conformer_states();
    std::lock_guard<std::mutex> rlk(reg.mu);
    for (ConformerBackendState* cs : reg.live) {
        if (!cs) continue;
        std::lock_guard<std::mutex> clk(cs->audio_lfm_mu);
        std::vector<uint64_t> to_evict;
        for (const auto& kv : cs->audio_lfm_slabs) {
            const auto& bufs = kv.second.desc.tracked_buffers;
            if (std::find(bufs.begin(), bufs.end(), buffer) != bufs.end()) {
                to_evict.push_back(kv.first);
            }
        }
        for (uint64_t sk : to_evict) {
            lfm_evict_slab_locked(*cs, sk);
        }
    }
}

bool try_execute_audio_fused_graph(BackendContext& ctx, ggml_cgraph* cgraph, ggml_status& out_status) {
    if (!cgraph) return false;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes < 3) return false;

    // 1. Shared-input multi-projection batch (e.g. Conformer pos_graph: 24x MUL_MAT(W_l, pos_emb) -> CPY)
    if (try_execute_shared_input_linear_batch(ctx, cgraph, out_status)) {
        return true;
    }

    // 2. Full-sequence RelPos FastConformer encoder
    if (try_execute_relpos_conformer_encoder(ctx, cgraph, out_status)) {
        return true;
    }

    // 2b. Cache-Aware Causal-Stem RelPos FastConformer + Prompt Adapter (Offline & Streaming)
    //     and 1-Launch RNN-T Joint / Predictor+Joint Decoders
    if (try_execute_audio_rnnt_joint(ctx, cgraph, out_status)) {
        return true;
    }
    if (try_execute_audio_rnnt_predictor_joint(ctx, cgraph, out_status)) {
        return true;
    }
    if (try_execute_audio_cache_aware_conformer(ctx, cgraph, out_status)) {
        return true;
    }

    // 3. 1-Launch Audio Causal Decoder (Qwen3-TTS Talker + CodePredictor, IndexTTS-2.5 GPT-2)
    if (try_execute_audio_causal_decoder(ctx, cgraph, out_status)) {
        return true;
    }

    // 4. 1-Launch Audio U-Net DiT + WaveNet CFM Estimator (IndexTTS-2.5 S2Mel)
    if (try_execute_audio_dit_cfm(ctx, cgraph, out_status)) {
        return true;
    }

    // 5. 1-Launch Audio Hybrid GDN + Global-Attn + Latent-MoE + AttnRes Decoder (ZONOS3-Mini)
    if (try_execute_audio_hybrid_gdn_moe(ctx, cgraph, out_status)) {
        return true;
    }

    // 6. 1-Launch Audio Unrolled LSTM / Stacked BiLSTM+AdaLN Duration Predictor (Kokoro-82M)
    if (try_execute_audio_unrolled_lstm_family(ctx, cgraph, out_status)) {
        return true;
    }

    // 7. 1-Launch Audio Multi-Stage AdaIN + Snake1D + Conv1D Vocoder Generator (Kokoro-82M)
    if (try_execute_audio_vocoder_generator(ctx, cgraph, out_status)) {
        return true;
    }

    // 8. 1-Launch Hybrid ShortConv + Gated-SWA Audio Encoder / Codebook Depthformer / Codec Decoder
    if (try_execute_audio_codebook_depthformer(ctx, cgraph, out_status)) {
        return true;
    }
    if (try_execute_audio_streaming_lfm_encoder(ctx, cgraph, out_status)) {
        return true;
    }
    if (try_execute_audio_streaming_lfm_codec(ctx, cgraph, out_status)) {
        return true;
    }

    return false;
}

} // namespace cv84x6::backend

#endif // CV84X6_ENABLE_BMLIB
