#include "audio_npu_ops.hpp"

#ifdef CV84X6_ENABLE_BMLIB

#include "buffer.hpp"
#include "common.hpp"
#include "conversion.hpp"
#include "device.hpp"
#include "fallback_view.hpp"
#include "static_program.hpp"
#include "tensor.hpp"
#include "weights.hpp"
#include "workers.hpp"
#include "cv84x6/jit_matmul.hpp"

#include <algorithm>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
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

} // namespace cv84x6::backend

#endif // CV84X6_ENABLE_BMLIB
