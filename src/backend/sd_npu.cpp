#include "sd_npu.hpp"
#include "conversion.hpp"
#include "workers.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace cv84x6::backend::sd_exec {

IonBuffer& SdRuntimeState::ensure_act_ion(BareRuntime& rt, size_t need_bytes, bool mmap) {
    const size_t aligned = align_up_sz(std::max<size_t>(need_bytes, 4096u), 4096u);
    if (!act_ion.valid() || act_ion.size() < aligned) {
        act_ion = rt.alloc_ion(aligned);
        if (mmap) act_ion.map();
    }
    return act_ion;
}

IonBuffer& SdRuntimeState::ensure_aux_ion(BareRuntime& rt, size_t need_bytes, bool mmap) {
    const size_t aligned = align_up_sz(std::max<size_t>(need_bytes, 4096u), 4096u);
    if (!aux_ion.valid() || aux_ion.size() < aligned) {
        aux_ion = rt.alloc_ion(aligned);
        if (mmap) aux_ion.map();
    }
    return aux_ion;
}

IonBuffer& SdRuntimeState::ensure_resident_ion_preserve(BareRuntime& rt, size_t need_bytes,
                                                        size_t live_bytes, bool mmap) {
    const size_t aligned = align_up_sz(std::max<size_t>(need_bytes, 4096u), 4096u);
    if (!resident_ion.valid() || resident_ion.size() < aligned) {
        IonBuffer next = rt.alloc_ion(aligned);
        if (mmap) next.map();
        if (resident_ion.valid() && live_bytes > 0) {
            const size_t copy_n = std::min(live_bytes, resident_ion.size());
            next.copy_from(resident_ion, 0, 0, copy_n);
        }
        resident_ion = std::move(next);
    }
    return resident_ion;
}

detail::StaticProgram&
SdRuntimeState::get_or_build_program(BareRuntime& rt, uint64_t key, bool mmap,
                                     const std::function<void(MultiCoreCmdBuffer&)>& emit_fn) {
    auto it = prog_cache.find(key);
    if (it != prog_cache.end()) {
        stats.plan_cache_hits++;
        return it->second;
    }
    stats.plan_cache_misses++;
    const auto t0 = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prog_cache.size() >= kMaxSdPrograms && !prog_lru.empty()) {
        // Must synchronize before evicting a StaticProgram whose command buffer may be in-flight.
        rt.sync_if_inflight();
        if (profile_enabled) prof.prog_evicts++;
        prog_cache.erase(prog_lru.front());
        prog_lru.pop_front();
    }
    MultiCoreCmdBuffer cmd(rt.topology());
    emit_fn(cmd);
    cmd.finalize();
    auto ins = prog_cache.emplace(key, detail::StaticProgram::upload(rt, cmd, mmap));
    prog_lru.push_back(key);
    if (profile_enabled) {
        prof.prog_compile_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return ins.first->second;
}

void stage_bf16_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
    if (n == 0) return;
    uint8_t* p = mmap ? static_cast<uint8_t*>(ion.map()) : nullptr;
    if (p) {
        f32_to_bf16_vec(src, reinterpret_cast<uint16_t*>(p + off), n);
    } else {
        std::vector<uint16_t> tmp(n);
        f32_to_bf16_vec(src, tmp.data(), n);
        ion.upload(tmp.data(), n * sizeof(uint16_t), off);
    }
}

void upload_bf16_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
    if (n == 0) return;
    uint8_t* p = mmap ? static_cast<uint8_t*>(ion.map()) : nullptr;
    if (p) {
        f32_to_bf16_vec(src, reinterpret_cast<uint16_t*>(p + off), n);
        ion.flush(off, n * sizeof(uint16_t));
    } else {
        std::vector<uint16_t> tmp(n);
        f32_to_bf16_vec(src, tmp.data(), n);
        ion.upload(tmp.data(), n * sizeof(uint16_t), off);
    }
}

void stage_f32_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
    if (n == 0) return;
    const size_t bytes = n * sizeof(float);
    uint8_t* p = mmap ? static_cast<uint8_t*>(ion.map()) : nullptr;
    if (p) {
        std::memcpy(p + off, src, bytes);
    } else {
        ion.upload(src, bytes, off);
    }
}

void upload_f32_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
    if (n == 0) return;
    const size_t bytes = n * sizeof(float);
    uint8_t* p = mmap ? static_cast<uint8_t*>(ion.map()) : nullptr;
    if (p) {
        std::memcpy(p + off, src, bytes);
        ion.flush(off, bytes);
    } else {
        ion.upload(src, bytes, off);
    }
}

void download_bf16_from_ion(IonBuffer& ion, uint64_t off, float* dst, size_t n, bool mmap) {
    if (n == 0) return;
    const uint8_t* p = mmap ? static_cast<const uint8_t*>(ion.map()) : nullptr;
    if (p) {
        ion.invalidate(off, n * sizeof(uint16_t));
        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(p + off), dst, n);
    } else {
        std::vector<uint16_t> tmp(n);
        ion.download(tmp.data(), n * sizeof(uint16_t), off);
        bf16_to_f32_vec(tmp.data(), dst, n);
    }
}

void stage_tensor_as_bf16(IonBuffer& ion, uint64_t off, const ggml_tensor* src, size_t n, bool mmap) {
    if (n == 0) return;
    if (mmap && src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src)) {
        const ggml_tensor* base = src->view_src ? src->view_src : src;
        if (base->buffer && !ggml_backend_buffer_is_host(base->buffer)) {
            if (auto* bctx = find_buffer(base->buffer)) {
                const uint64_t src_off = bctx->offset_of(base) + (src->view_src ? src->view_offs : 0u);
                bool has_shadow = false;
                {
                    std::lock_guard<std::mutex> lk(bctx->mu);
                    has_shadow = (bctx->host_shadows.find(bctx->offset_of(base)) != bctx->host_shadows.end());
                }
                if (!has_shadow && bctx->ion.valid()) {
                    const uint8_t* sp = static_cast<const uint8_t*>(bctx->ion.map());
                    uint8_t* dp = static_cast<uint8_t*>(ion.map());
                    if (sp && dp) {
                        bctx->ion.invalidate(src_off, n * sizeof(float));
                        f32_to_bf16_vec(reinterpret_cast<const float*>(sp + src_off),
                                        reinterpret_cast<uint16_t*>(dp + off), n);
                        return;
                    }
                }
            }
        }
    }
    auto v = fetch_tensor_as_f32_flat(src);
    stage_bf16_to_ion(ion, off, v.data(), n, mmap);
}

void upload_tensor_as_bf16(IonBuffer& ion, uint64_t off, const ggml_tensor* src, size_t n, bool mmap) {
    if (n == 0) return;
    stage_tensor_as_bf16(ion, off, src, n, mmap);
    if (mmap && ion.is_mapped()) {
        ion.flush(off, n * sizeof(uint16_t));
    }
}

void download_bf16_to_tensor(IonBuffer& ion, uint64_t off, const ggml_tensor* dst, size_t n, bool mmap) {
    if (n == 0) return;
    if (mmap && dst && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst)) {
        const ggml_tensor* base = dst->view_src ? dst->view_src : dst;
        if (base->buffer && !ggml_backend_buffer_is_host(base->buffer)) {
            if (auto* bctx = find_buffer(base->buffer)) {
                const uint64_t dst_off = bctx->offset_of(base) + (dst->view_src ? dst->view_offs : 0u);
                if (bctx->ion.valid()) {
                    const uint8_t* sp = static_cast<const uint8_t*>(ion.map());
                    uint8_t* dp = static_cast<uint8_t*>(bctx->ion.map());
                    if (sp && dp) {
                        ion.invalidate(off, n * sizeof(uint16_t));
                        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(sp + off),
                                        reinterpret_cast<float*>(dp + dst_off), n);
                        bctx->ion.flush(dst_off, n * sizeof(float));
                        std::lock_guard<std::mutex> lk(bctx->mu);
                        bctx->host_shadows.erase(bctx->offset_of(base));
                        return;
                    }
                }
            }
        }
    }
    std::vector<float> out_f32(n);
    download_bf16_from_ion(ion, off, out_f32.data(), n, mmap);
    store_f32_to_tensor(dst, out_f32);
}

bool execute_sd_segment_npu(BackendContext& ctx, SdRuntimeState& st, ResidentBf16Pool& pool,
                            const SdGraphSegment& seg) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return false;
    const bool mmap = ctx.opt_mmap_ion;
    const uint64_t topo_hash =
        (static_cast<uint64_t>(rt->topology().core_start) << 8) | rt->topology().num_cores;
    SegmentRun run{ctx, st, pool, seg, rt, mmap, topo_hash};
    switch (seg.kind) {
        case SdGraphSegment::Kind::FusedConv2D: return run.conv();
        case SdGraphSegment::Kind::Conv1DGemm: return run.conv1d_gemm();
        case SdGraphSegment::Kind::FusedGroupNorm2D: return run.group_norm();
        case SdGraphSegment::Kind::FusedResNet2D: return run.resnet();
        case SdGraphSegment::Kind::Upsample2D: return run.upsample();
        case SdGraphSegment::Kind::AdaLNZero: return run.adaln();
        case SdGraphSegment::Kind::GatedResidual: return run.gated_residual();
        case SdGraphSegment::Kind::JointAttention: return run.attention();
        case SdGraphSegment::Kind::Linear2D: return run.linear();
        case SdGraphSegment::Kind::MultiAxisRope: return run.multiaxis_rope();
        case SdGraphSegment::Kind::Norm2D: return run.norm();
        case SdGraphSegment::Kind::Glu2D: return run.glu();
        case SdGraphSegment::Kind::LayoutTransform2D: return run.layout_transform();
        case SdGraphSegment::Kind::Elementwise2D: return run.elementwise();
        case SdGraphSegment::Kind::Concat2D: return run.concat();
        case SdGraphSegment::Kind::FusedDualLinearGlu: return run.fused_dual_linear_glu(false);
        case SdGraphSegment::Kind::FusedAdaLnDualLinearGlu: return run.fused_dual_linear_glu(true);
        case SdGraphSegment::Kind::FusedLinearGlu: return run.fused_linear_glu();
        case SdGraphSegment::Kind::FusedLinearResidual: return run.fused_linear_residual();
        case SdGraphSegment::Kind::FusedAdaLnLinear: return run.fused_adaln_linear();
        case SdGraphSegment::Kind::FusedLinearNormGatedRes: return run.fused_linear_norm_gated_res();
        case SdGraphSegment::Kind::FusedNormLinear: return run.fused_norm_linear(false);
        case SdGraphSegment::Kind::FusedNormLinearGlu: return run.fused_norm_linear(true);
        case SdGraphSegment::Kind::FusedLinearGatedRes: return run.fused_linear_gated_res();
        case SdGraphSegment::Kind::FusedAdaLnLinearGlu: return run.fused_adaln_linear_glu();
        case SdGraphSegment::Kind::BatchedLinear2D: return run.batched_linear();
        case SdGraphSegment::Kind::BatchedMlpBlock: return run.batched_mlp_block();
        case SdGraphSegment::Kind::FusedViTBlock: return run.fused_vit_block();
        case SdGraphSegment::Kind::FusedCfgDitBlock: return run.fused_cfg_dit_block();
        case SdGraphSegment::Kind::FusedPostLnEncoderBlock: return run.fused_post_ln_encoder_block();
        case SdGraphSegment::Kind::FusedAdaLnMlpStack: return run.fused_adaln_mlp_stack();
        case SdGraphSegment::Kind::FusedNormMlpRes: return run.fused_norm_mlp_res();
        case SdGraphSegment::Kind::RelPosSelfAttn: return run.relpos_self_attn();
        case SdGraphSegment::Kind::AudioConv1D: return run.audio_conv1d();
        case SdGraphSegment::Kind::ConvTranspose1D: return run.conv_transpose_1d();
        case SdGraphSegment::Kind::Snake1D: return run.snake_1d();
        case SdGraphSegment::Kind::Activation1D: return run.activation_1d();
        case SdGraphSegment::Kind::FusedConv3D: return run.conv3d();
        case SdGraphSegment::Kind::DirectCopy4D: return run.direct_copy_4d();
    }
    return false;
}

} // namespace cv84x6::backend::sd_exec
