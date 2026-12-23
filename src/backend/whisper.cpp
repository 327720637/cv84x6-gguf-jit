#include "whisper_state.hpp"
#include "conversion.hpp"
#include "half_pair.hpp"

#include <algorithm>
#include <cstring>

namespace cv84x6::backend {

WhisperBackendState& get_whisper_state(BackendContext& ctx) {
    if (!ctx.whisper_state_owner) {
        ctx.whisper_state_owner = std::make_shared<WhisperBackendState>();
    }
    return *ctx.whisper_state_owner;
}

uint64_t whisper_buf_signature(const BufferContext* bctx, const ggml_tensor* t) {
    if (!bctx || !t) return 0;
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes < 16u) return 0;
    uint64_t sample[4] = {0, 0, 0, 0};
    const uint64_t off = bctx->offset_of(t);
    bctx->read_raw(off, &sample[0], 16u);
    bctx->read_raw(off + nbytes - 16u, &sample[2], 16u);
    uint64_t h = 0x57484953504552ULL ^ nbytes;
    for (uint64_t v : sample) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

uint64_t whisper_vec_signature(const float* data, size_t n_floats) {
    const size_t nbytes = n_floats * sizeof(float);
    if (nbytes < 16u) return 0;
    uint64_t sample[4] = {0, 0, 0, 0};
    std::memcpy(&sample[0], data, 16u);
    std::memcpy(&sample[2], reinterpret_cast<const uint8_t*>(data) + nbytes - 16u, 16u);
    uint64_t h = 0x57484953504552ULL ^ nbytes;
    for (uint64_t v : sample) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

// Pack a list of 2D GGML weights from wbuf into a single contiguous 256B-aligned ION slab.
// Supports F16/BF16/F32 -> BF16 and Q8_0/Q5_0/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K -> lossless DQ2.
bool build_whisper_weight_slab(BareRuntime& rt, ggml_backend_buffer_t w_ggml_buf, BufferContext* wbuf,
                               const std::vector<std::pair<const ggml_tensor*, uint32_t>>& reqs, uint64_t slab_key,
                               WhisperPackedSlab& out_slab) {
    if (out_slab.ion.valid() && out_slab.key == slab_key) {
        return true;
    }

    struct StagedItem {
        uint64_t src_off = 0;
        WhisperPackedMat meta;
        std::vector<uint8_t> w_bytes;
        std::vector<uint8_t> q_bytes;
    };

    std::unordered_map<uint64_t, size_t> seen;
    std::vector<StagedItem> items;
    items.reserve(reqs.size());
    std::unordered_map<uint64_t, WhisperPackedMat> direct_entries;

    for (const auto& [t, n_pad_req] : reqs) {
        if (!t) continue;
        if (t->buffer != w_ggml_buf) return false;
        const uint64_t src_off = wbuf->offset_of(t);
        const uint32_t K = static_cast<uint32_t>(t->ne[0]);
        const uint32_t N = static_cast<uint32_t>(t->ne[1]);
        const uint32_t N_pad = (n_pad_req >= N && n_pad_req > 0) ? n_pad_req : align_up(N, 16u);
        const uint64_t map_key = src_off ^ (static_cast<uint64_t>(N_pad) << 40);
        if (seen.count(map_key) || direct_entries.count(map_key)) continue;

        // Zero-copy reuse when BufferContext already repacked this quantized tensor in-place
        {
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto rit = wbuf->repacked_map.find(src_off);
            if (rit != wbuf->repacked_map.end()) {
                const auto& meta = rit->second;
                if (meta.orig_type == t->type && meta.K == K && meta.N == N &&
                    meta.E == 1u && N_pad == N) {
                    WhisperPackedMat dm;
                    dm.is_dq2 = true;
                    dm.weight_tag = kTagLayerWeights;
                    dm.K = K;
                    dm.N_orig = N;
                    dm.N_pad = N_pad;
                    dm.weight_bits = meta.weight_bits;
                    dm.group_size = meta.group_size;
                    dm.sym_zp_bf16 = meta.sym_zp_bf16;
                    dm.w_offset = meta.w_offset;
                    dm.w_hi_offset = (meta.weight_bits == 5u || meta.weight_bits == 6u)
                                         ? (meta.w_offset + static_cast<uint64_t>(N) * (K / 2u))
                                         : 0ULL;
                    dm.q_offset = meta.q_offset;
                    direct_entries.emplace(map_key, dm);
                    continue;
                }
            }
        }
        seen[map_key] = items.size();

        StagedItem item;
        item.src_off = map_key;
        item.meta.K = K;
        item.meta.N_orig = N;
        item.meta.N_pad = N_pad;

        const size_t raw_bytes = ggml_nbytes(t);
        std::vector<uint8_t> raw(raw_bytes);
        wbuf->read_raw(src_off, raw.data(), raw_bytes);

        if (t->type == GGML_TYPE_F16) {
            item.meta.is_dq2 = false;
            std::vector<uint16_t> bf(static_cast<size_t>(N_pad) * K, 0u);
            const auto* src16 = reinterpret_cast<const uint16_t*>(raw.data());
            detail::round_half_weights(src16, bf.data(), static_cast<size_t>(N) * K);
            item.w_bytes.resize(bf.size() * sizeof(uint16_t));
            std::memcpy(item.w_bytes.data(), bf.data(), item.w_bytes.size());
        } else if (t->type == GGML_TYPE_BF16) {
            item.meta.is_dq2 = false;
            item.w_bytes.assign(static_cast<size_t>(N_pad) * K * sizeof(uint16_t), 0u);
            std::memcpy(item.w_bytes.data(), raw.data(), static_cast<size_t>(N) * K * sizeof(uint16_t));
        } else if (t->type == GGML_TYPE_F32) {
            item.meta.is_dq2 = false;
            std::vector<uint16_t> bf(static_cast<size_t>(N_pad) * K, 0u);
            const auto* src32 = reinterpret_cast<const float*>(raw.data());
            f32_to_bf16_vec(src32, bf.data(), static_cast<size_t>(N) * K);
            item.w_bytes.resize(bf.size() * sizeof(uint16_t));
            std::memcpy(item.w_bytes.data(), bf.data(), item.w_bytes.size());
        } else if (t->type == GGML_TYPE_Q5_0) {
            Dq2PackedWeight pk = repack_q5_0_to_dq2(raw.data(), N, K, /*compact_w5=*/true,
                                                    /*compact_sym_scale=*/true, N_pad);
            item.meta.is_dq2 = true;
            item.meta.weight_bits = pk.weight_bits;
            item.meta.group_size = pk.group_size;
            item.meta.sym_zp_bf16 = pk.sym_zp_bf16;
            item.w_bytes = std::move(pk.weights);
            if (pk.has_sym_scale_2b()) {
                item.q_bytes.resize(pk.scale_bf16.size() * sizeof(uint16_t));
                std::memcpy(item.q_bytes.data(), pk.scale_bf16.data(), item.q_bytes.size());
            } else {
                item.q_bytes.resize(pk.scale_zp.size() * sizeof(uint32_t));
                std::memcpy(item.q_bytes.data(), pk.scale_zp.data(), item.q_bytes.size());
            }
        } else {
            GgmlType gt{};
            if (!map_ggml_quant_type(t->type, gt)) return false;
            GgufTensorInfo info;
            info.name = t->name;
            info.ndim = 2;
            info.gguf_dims = {K, N};
            info.shape = {N, K};
            info.type = gt;
            info.nbytes = raw_bytes;
            info.data = raw.data();
            RepackOptions ropts;
            ropts.compact_q5k = true;
            ropts.compact_q6k = true;
            ropts.compact_sym_scale = !env_flag("CV84X6_DISABLE_SYM_SCALE_2B") &&
                                      (gt == GgmlType::Q4_0 || gt == GgmlType::Q8_0);
            const int n_thr = std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency()));
            Dq2PackedWeight pk = repack_tensor_to_dq2_parallel(info, n_thr, ropts);
            item.meta.is_dq2 = true;
            item.meta.weight_bits = pk.weight_bits;
            item.meta.group_size = pk.group_size;
            item.meta.sym_zp_bf16 = pk.sym_zp_bf16;

            if (N_pad == N) {
                item.w_bytes = std::move(pk.weights);
                if (pk.has_sym_scale_2b()) {
                    item.q_bytes.resize(pk.scale_bf16.size() * sizeof(uint16_t));
                    std::memcpy(item.q_bytes.data(), pk.scale_bf16.data(), item.q_bytes.size());
                } else {
                    item.q_bytes.resize(pk.scale_zp.size() * sizeof(uint32_t));
                    std::memcpy(item.q_bytes.data(), pk.scale_zp.data(), item.q_bytes.size());
                }
            } else {
                // Zero-pad trailing rows [N .. N_pad) for non-multiple-of-16 vocab heads
                const size_t p0_row = pk.plane0_k_bytes();
                const size_t p1_row = pk.plane1_k_bytes();
                item.w_bytes.assign(static_cast<size_t>(N_pad) * (p0_row + p1_row), 0u);
                std::memcpy(item.w_bytes.data(), pk.weights.data(), static_cast<size_t>(N) * p0_row);
                if (p1_row > 0) {
                    std::memcpy(item.w_bytes.data() + static_cast<size_t>(N_pad) * p0_row,
                                pk.weights.data() + static_cast<size_t>(N) * p0_row,
                                static_cast<size_t>(N) * p1_row);
                }
                const size_t ng = K / pk.group_size;
                if (pk.has_sym_scale_2b()) {
                    item.q_bytes.assign(static_cast<size_t>(N_pad) * ng * sizeof(uint16_t), 0u);
                    std::memcpy(item.q_bytes.data(), pk.scale_bf16.data(),
                                pk.scale_bf16.size() * sizeof(uint16_t));
                } else {
                    item.q_bytes.assign(static_cast<size_t>(N_pad) * ng * sizeof(uint32_t), 0u);
                    std::memcpy(item.q_bytes.data(), pk.scale_zp.data(),
                                pk.scale_zp.size() * sizeof(uint32_t));
                }
            }
        }
        items.push_back(std::move(item));
    }

    uint64_t total_bytes = 0;
    for (auto& it : items) {
        total_bytes = align_up_sz(static_cast<size_t>(total_bytes), 256u);
        it.meta.w_offset = total_bytes;
        if (it.meta.is_dq2 && (it.meta.weight_bits == 5u || it.meta.weight_bits == 6u)) {
            const uint64_t p0_bytes = static_cast<uint64_t>(it.meta.N_pad) * (it.meta.K / 2u);
            it.meta.w_hi_offset = it.meta.w_offset + p0_bytes;
        }
        total_bytes += it.w_bytes.size();
        if (!it.q_bytes.empty()) {
            total_bytes = align_up_sz(static_cast<size_t>(total_bytes), 256u);
            it.meta.q_offset = total_bytes;
            total_bytes += it.q_bytes.size();
        }
    }
    total_bytes = align_up_sz(static_cast<size_t>(std::max<uint64_t>(total_bytes, 4096ULL)), 4096u);

    out_slab.ion.release();
    out_slab.entries = std::move(direct_entries);
    out_slab.ion = rt.alloc_ion(static_cast<size_t>(total_bytes));
    for (const auto& it : items) {
        out_slab.ion.upload(it.w_bytes.data(), it.w_bytes.size(), it.meta.w_offset);
        if (!it.q_bytes.empty()) {
            out_slab.ion.upload(it.q_bytes.data(), it.q_bytes.size(), it.meta.q_offset);
        }
        out_slab.entries[it.src_off] = it.meta;
    }
    out_slab.key = slab_key;
    return true;
}

const WhisperPackedMat& find_whisper_mat(const WhisperPackedSlab& slab, const BufferContext* wbuf,
                                         const ggml_tensor* t, uint32_t n_pad_req) {
    const uint32_t N = static_cast<uint32_t>(t->ne[1]);
    const uint32_t N_pad = (n_pad_req >= N && n_pad_req > 0) ? n_pad_req : align_up(N, 16u);
    const uint64_t key = wbuf->offset_of(t) ^ (static_cast<uint64_t>(N_pad) << 40);
    return slab.entries.at(key);
}

// Emit either a BF16 dense or DQ2 quantized linear projection (+ optional F32 bias + optional GELU).
void emit_whisper_linear(MultiCoreCmdBuffer& cmd, uint32_t M, uint64_t in_off, uint8_t out_tag, uint64_t out_off,
                         const WhisperPackedMat& mat, const BufferContext* wbuf, const ggml_tensor* bias_t,
                         MatMulPostAct post_act) {
    if (!mat.is_dq2) {
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = mat.K;
        mm.N = mat.N_pad;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.tag_output = out_tag;
        mm.offset_output = out_off;
        mm.tag_weight = mat.weight_tag;
        mm.offset_weight = mat.w_offset;
        mm.has_bias = (bias_t != nullptr);
        mm.tag_bias = kTagLayerWeights;
        mm.offset_bias = bias_t ? wbuf->offset_of(bias_t) : 0ULL;
        mm.post_act = post_act;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(0x18);
        return;
    }

    if (bias_t != nullptr) {
        Dq2MultiMatMulConfig mm;
        mm.M = M;
        mm.K = mat.K;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.emit_barriers = false;
        Dq2MultiProjSpec pr;
        pr.N = mat.N_pad;
        pr.group_size = mat.group_size;
        pr.weight_bits = mat.weight_bits;
        pr.weight_signed = false;
        pr.sym_zp_bf16 = mat.sym_zp_bf16;
        pr.tag_output = out_tag;
        pr.offset_output = out_off;
        pr.tag_weight = mat.weight_tag;
        pr.offset_weight = mat.w_offset;
        pr.offset_weight_hi = mat.w_hi_offset;
        pr.tag_scale_zp = mat.weight_tag;
        pr.offset_scale_zp = mat.q_offset;
        pr.has_bias = true;
        pr.tag_bias = kTagLayerWeights;
        pr.offset_bias = wbuf->offset_of(bias_t);
        mm.projs.push_back(pr);
        emit_dq2_multi_matmul_4core(cmd, mm);
    } else {
        Dq2MatMulConfig mm;
        mm.M = M;
        mm.K = mat.K;
        mm.N = mat.N_pad;
        mm.group_size = mat.group_size;
        mm.weight_bits = mat.weight_bits;
        mm.weight_signed = false;
        mm.sym_zp_bf16 = mat.sym_zp_bf16;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.tag_output = out_tag;
        mm.offset_output = out_off;
        mm.tag_weight = mat.weight_tag;
        mm.offset_weight = mat.w_offset;
        mm.offset_weight_hi = mat.w_hi_offset;
        mm.tag_scale_zp = mat.weight_tag;
        mm.offset_scale_zp = mat.q_offset;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    }
    cmd.emit_all_cores_barrier(0x18);

    if (post_act != MatMulPostAct::None) {
        GeluConfig gc;
        gc.M = M;
        gc.N = mat.N_pad;
        gc.gelu_erf = (post_act == MatMulPostAct::GeluErf);
        gc.tag_input = out_tag;
        gc.tag_output = out_tag;
        gc.offset_input = out_off;
        gc.offset_output = out_off;
        gc.emit_end_barrier = true;
        gc.barrier_msg_id = 0x18;
        emit_gelu_4core(cmd, gc);
    }
}

// Emit fused Q + K + V projections (uses shared-input multi-proj for DQ2, 3 BF16 matmuls for BF16).
void emit_whisper_qkv(MultiCoreCmdBuffer& cmd, uint32_t M, uint64_t in_off, uint64_t q_off, uint64_t k_off,
                      uint64_t v_off, const WhisperPackedMat& qm, const ggml_tensor* qb, const WhisperPackedMat& km,
                      const ggml_tensor* kb, const WhisperPackedMat& vm, const ggml_tensor* vb,
                      const BufferContext* wbuf) {
    if (qm.is_dq2 && km.is_dq2 && vm.is_dq2) {
        Dq2MultiMatMulConfig mm;
        mm.M = M;
        mm.K = qm.K;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.emit_barriers = false;
        auto add_p = [&](const WhisperPackedMat& m, const ggml_tensor* b, uint64_t o) {
            Dq2MultiProjSpec pr;
            pr.N = m.N_pad;
            pr.group_size = m.group_size;
            pr.weight_bits = m.weight_bits;
            pr.weight_signed = false;
            pr.sym_zp_bf16 = m.sym_zp_bf16;
            pr.tag_output = kTagActNeuron;
            pr.offset_output = o;
            pr.tag_weight = m.weight_tag;
            pr.offset_weight = m.w_offset;
            pr.offset_weight_hi = m.w_hi_offset;
            pr.tag_scale_zp = m.weight_tag;
            pr.offset_scale_zp = m.q_offset;
            pr.has_bias = (b != nullptr);
            pr.tag_bias = kTagLayerWeights;
            pr.offset_bias = b ? wbuf->offset_of(b) : 0ULL;
            mm.projs.push_back(pr);
        };
        add_p(qm, qb, q_off);
        add_p(km, kb, k_off);
        add_p(vm, vb, v_off);
        emit_dq2_multi_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(0x18);
        return;
    }
    emit_whisper_linear(cmd, M, in_off, kTagActNeuron, q_off, qm, wbuf, qb);
    emit_whisper_linear(cmd, M, in_off, kTagActNeuron, k_off, km, wbuf, kb);
    emit_whisper_linear(cmd, M, in_off, kTagActNeuron, v_off, vm, wbuf, vb);
}

} // namespace cv84x6::backend
