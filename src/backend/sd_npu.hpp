#pragma once

#include "sd_state.hpp"
#include "buffer.hpp"
#include "tensor.hpp"

namespace cv84x6::backend::sd_exec {

inline uint64_t hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

void upload_bf16_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap);
void stage_bf16_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap);
void upload_f32_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap);
void stage_f32_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap);
void download_bf16_from_ion(IonBuffer& ion, uint64_t off, float* dst, size_t n, bool mmap);
void upload_tensor_as_bf16(IonBuffer& ion, uint64_t off, const ggml_tensor* src, size_t n, bool mmap);
void stage_tensor_as_bf16(IonBuffer& ion, uint64_t off, const ggml_tensor* src, size_t n, bool mmap);
void download_bf16_to_tensor(IonBuffer& ion, uint64_t off, const ggml_tensor* dst, size_t n, bool mmap);

struct SegmentRun {
    BackendContext& ctx;
    SdRuntimeState& st;
    const SdGraphSegment& seg;
    BareRuntime* rt;
    bool mmap;
    uint64_t topo_hash;

    bool conv();
    bool group_norm();
    bool resnet();
    bool upsample();
    bool adaln();
    bool gated_residual();
    bool attention();
    bool linear();
};

} // namespace cv84x6::backend::sd_exec
