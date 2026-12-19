#include "cv84x6/ggml_backend.hpp"
#include "cv84x6/ggml_graph_plan.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "cv84x6/types.hpp"
#include "cv84x6/vision.hpp"

#ifdef CV84X6_ENABLE_BMLIB
#include "cv84x6/runtime.hpp"
#endif

#include "ggml-backend-impl.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

using namespace cv84x6;

// ============================================================================
// Environment-controlled diagnostics & ablation toggles (all silent/ON by default)
// ============================================================================

inline int32_t op_param_i32(const ggml_tensor* t, int idx) {
    return t->op_params[idx];
}

inline float op_param_f32(const ggml_tensor* t, int idx) {
    float v = 0.0f;
    std::memcpy(&v, &t->op_params[idx], sizeof(float));
    return v;
}

inline bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline int env_int(const char* name, int def_val) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def_val;
    return std::atoi(v);
}

#ifdef CV84X6_ENABLE_BMLIB
// Fast F32 <-> BF16 conversion (NEON-accelerated on aarch64 EVB)
void f32_to_bf16_vec(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t bias_base = vdupq_n_u32(0x7FFFu);
    const uint32x4_t one = vdupq_n_u32(1u);
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);
    for (; i + 4 <= n; i += 4) {
        uint32x4_t u = vld1q_u32(reinterpret_cast<const uint32_t*>(src + i));
        uint32x4_t is_nan = vcgtq_u32(vandq_u32(u, abs_mask), inf_bits);
        uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), one);
        uint32x4_t rounded = vshrq_n_u32(vaddq_u32(u, vaddq_u32(bias_base, lsb)), 16);
        uint32x4_t nan_val = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040u));
        uint32x4_t res32 = vbslq_u32(is_nan, nan_val, rounded);
        vst1_u16(dst + i, vmovn_u32(res32));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_bf16(src[i]);
    }
}

void bf16_to_f32_vec(const uint16_t* src, float* dst, size_t n) {
#if defined(__aarch64__)
    const size_t n4 = n & ~static_cast<size_t>(3u);
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(n4 >= 65536)
#endif
    for (size_t i = 0; i < n4; i += 4) {
        uint16x4_t b = vld1_u16(src + i);
        uint32x4_t u = vshll_n_u16(b, 16);
        vst1q_u32(reinterpret_cast<uint32_t*>(dst + i), u);
    }
    for (size_t i = n4; i < n; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#else
    for (size_t i = 0; i < n; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
#endif
}
#endif // CV84X6_ENABLE_BMLIB

bool map_ggml_quant_type(ggml_type tp, GgmlType& out) {
    switch (tp) {
        case GGML_TYPE_Q4_K: out = GgmlType::Q4_K; return true;
        case GGML_TYPE_Q5_K: out = GgmlType::Q5_K; return true;
        case GGML_TYPE_Q6_K: out = GgmlType::Q6_K; return true;
        case GGML_TYPE_Q8_0: out = GgmlType::Q8_0; return true;
        case GGML_TYPE_Q4_0: out = GgmlType::Q4_0; return true;
        case GGML_TYPE_Q4_1: out = GgmlType::Q4_1; return true;
        default: return false;
    }
}

bool is_repackable_2d_weight(const ggml_tensor* t) {
    if (!t) return false;
    GgmlType gt{};
    if (!map_ggml_quant_type(t->type, gt)) return false;
    if (t->ne[2] != 1 || t->ne[3] != 1) return false;
    const uint64_t K = static_cast<uint64_t>(t->ne[0]);
    const uint64_t N = static_cast<uint64_t>(t->ne[1]);
    if (N == 0 || K == 0 || (K % 32u) != 0) return false;
    if ((gt == GgmlType::Q5_K || gt == GgmlType::Q6_K) && (K % 256u) != 0) return false;
    return true;
}

void calc_repacked_layout(const ggml_tensor* t,
                          size_t& out_w_bytes,
                          size_t& out_q_offset,
                          size_t& out_q_bytes,
                          size_t& out_total_bytes,
                          uint32_t& out_bits,
                          uint32_t& out_group_size) {
    const size_t K = static_cast<size_t>(t->ne[0]);
    const size_t N = static_cast<size_t>(t->ne[1]);
    out_group_size = 32u;
    switch (t->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            out_bits = 4u;
            out_w_bytes = N * (K / 2u);
            break;
        case GGML_TYPE_Q5_K:
            out_bits = 5u;
            out_w_bytes = N * (K / 2u) + N * (K / 8u);
            break;
        case GGML_TYPE_Q6_K:
            out_bits = 6u;
            out_w_bytes = N * (K / 2u) + N * (K / 4u);
            break;
        case GGML_TYPE_Q8_0:
        default:
            out_bits = 8u;
            out_w_bytes = N * K;
            break;
    }
    out_q_bytes = N * (K / out_group_size) * sizeof(uint32_t);
    out_q_offset = align_up_sz(out_w_bytes, 4096u);
    out_total_bytes = align_up_sz(out_q_offset + out_q_bytes, 4096u);
}

// ============================================================================
// Device & Shared Runtime Singleton (RAII, 100% ION cleanup on teardown)
// ============================================================================

struct Cv84x6DeviceContext {
    std::mutex mu;
#ifdef CV84X6_ENABLE_BMLIB
    std::unique_ptr<BareRuntime> rt;
    bool rt_init_failed = false;
    bool poison_done = false;
#endif
    std::atomic<size_t> active_ion_bytes{0};

#ifdef CV84X6_ENABLE_BMLIB
    BareRuntime* ensure_runtime() {
        std::lock_guard<std::mutex> lk(mu);
        if (!rt && !rt_init_failed) {
            try {
                rt = std::make_unique<BareRuntime>(0);
                // Optional NaN poison stress test before any model allocation
                int poison_mib = env_int("CV84X6_POISON_ION_MIB", 0);
                if (poison_mib > 0 && !poison_done) {
                    poison_done = true;
                    size_t total_bytes = static_cast<size_t>(poison_mib) * 1024ULL * 1024ULL;
                    size_t chunk = 64ULL * 1024ULL * 1024ULL;
                    std::vector<uint32_t> pattern(chunk / 4u, 0x7FFF7FFFu);
                    std::vector<IonBuffer> slabs;
                    size_t rem = total_bytes;
                    while (rem > 0) {
                        size_t cur = std::min(rem, chunk);
                        IonBuffer slab = rt->alloc_ion(cur);
                        slab.upload(pattern.data(), cur, 0);
                        slabs.push_back(std::move(slab));
                        rem -= cur;
                    }
                    slabs.clear(); // Immediately release poisoned ION back to pool
                    if (env_flag("CV84X6_GGML_DEBUG")) {
                        std::fprintf(stderr, "[cv84x6-ggml] poisoned and released %d MiB ION with 0x7FFF7FFF\n",
                                     poison_mib);
                    }
                }
            } catch (const std::exception& e) {
                rt_init_failed = true;
                std::fprintf(stderr, "[cv84x6-ggml] BareRuntime init failed: %s\n", e.what());
            }
        }
        return rt.get();
    }
#endif
};

// ============================================================================
// Custom ION Buffer (Zero-Requantization Repack on Weight Load + Shadow Cache)
// ============================================================================

struct RepackedTensorInfo {
    uint64_t w_offset = 0;  // Offset inside owning buffer
    uint64_t q_offset = 0;  // Offset of scale_zp inside owning buffer
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t weight_bits = 4;
    uint32_t group_size = 32;
    ggml_type orig_type = GGML_TYPE_Q4_K;
    // Only kept on host mock mode (non-bmlib) for exact CPU simulation tests
#ifndef CV84X6_ENABLE_BMLIB
    Dq2PackedWeight host_packed;
#endif
};

struct HostShadowEntry {
    std::vector<uint8_t> bytes;
    bool valid_for_get = false; // If true, get_tensor reads directly from host shadow
};

struct Cv84x6BufferContext {
    Cv84x6DeviceContext* dev_ctx = nullptr;
    size_t size = 0;
    uint64_t base_addr = 0;
    std::atomic<uint64_t> clear_epoch{0};

#ifdef CV84X6_ENABLE_BMLIB
    IonBuffer ion;
#else
    std::vector<uint8_t> host_mem;
#endif

    std::mutex mu;
    // Keyed by byte offset inside this buffer
    std::unordered_map<uint64_t, RepackedTensorInfo> repacked_map;
    // Partial staging for chunked set_tensor on repacked weights (if ever used)
    std::unordered_map<uint64_t, std::vector<uint8_t>> partial_staging;
    // Host shadow for small compute inputs/outputs (zero D2S/S2D bounce!)
    std::unordered_map<uint64_t, HostShadowEntry> host_shadows;
    // Transposed time-major [4, conv_dim] F32 shadow for GDN conv1d weights
#ifdef CV84X6_ENABLE_BMLIB
    std::unordered_map<uint64_t, IonBuffer> transposed_conv_w;
    // Shadow 4-row [4, conv_dim] F32 conv state buffer (llama.cpp allocates 3 rows)
    IonBuffer gdn_conv4_shadow;
    std::unordered_map<uint64_t, uint64_t> gdn_conv4_offsets;
#endif

    ~Cv84x6BufferContext() {
#ifdef CV84X6_ENABLE_BMLIB
        if (dev_ctx && ion.valid()) {
            dev_ctx->active_ion_bytes.fetch_sub(ion.size());
        }
        transposed_conv_w.clear();
        gdn_conv4_shadow.release();
        ion.release();
#endif
    }

    uint64_t offset_of(const ggml_tensor* t) const {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t->data)) - base_addr;
    }

    void write_raw(uint64_t off, const void* src, size_t nbytes) {
        if (nbytes == 0) return;
#ifdef CV84X6_ENABLE_BMLIB
        ion.upload(src, nbytes, static_cast<size_t>(off));
#else
        std::memcpy(host_mem.data() + off, src, nbytes);
#endif
    }

    void read_raw(uint64_t off, void* dst, size_t nbytes) const {
        if (nbytes == 0) return;
#ifdef CV84X6_ENABLE_BMLIB
        ion.download(dst, nbytes, static_cast<size_t>(off));
#else
        std::memcpy(dst, host_mem.data() + off, nbytes);
#endif
    }
};

// Track all live Cv84x6BufferContext* so graph_compute can resolve any tensor's buffer cleanly
struct BufferRegistry {
    std::mutex mu;
    std::unordered_map<ggml_backend_buffer_t, Cv84x6BufferContext*> map;

    void add(ggml_backend_buffer_t b, Cv84x6BufferContext* ctx) {
        std::lock_guard<std::mutex> lk(mu);
        map[b] = ctx;
    }
    void remove(ggml_backend_buffer_t b) {
        std::lock_guard<std::mutex> lk(mu);
        map.erase(b);
    }
    Cv84x6BufferContext* find(ggml_backend_buffer_t b) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(b);
        return (it != map.end()) ? it->second : nullptr;
    }
};

BufferRegistry& g_buf_reg() {
    static BufferRegistry reg;
    return reg;
}

bool read_tensor_to_host(const ggml_tensor* t, void* dst, size_t nbytes) {
    if (!t || !t->data || nbytes == 0) return false;
    if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        std::memcpy(dst, t->data, nbytes);
        return true;
    }
    auto* bctx = g_buf_reg().find(t->buffer);
    if (bctx) {
        uint64_t off = bctx->offset_of(t);
        {
            std::lock_guard<std::mutex> lk(bctx->mu);
            auto it = bctx->host_shadows.find(off);
            if (it != bctx->host_shadows.end() && it->second.bytes.size() >= nbytes) {
                std::memcpy(dst, it->second.bytes.data(), nbytes);
                return true;
            }
        }
        bctx->read_raw(off, dst, nbytes);
        return true;
    }
    ggml_backend_tensor_get(t, dst, 0, nbytes);
    return true;
}

void write_tensor_from_host(const ggml_tensor* t, const void* src, size_t nbytes, bool cache_only = false) {
    if (!t || !t->data || nbytes == 0) return;
    if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        std::memcpy(t->data, src, nbytes);
        return;
    }
    auto* bctx = g_buf_reg().find(t->buffer);
    if (bctx) {
        uint64_t off = bctx->offset_of(t);
        if (cache_only) {
            std::lock_guard<std::mutex> lk(bctx->mu);
            auto& entry = bctx->host_shadows[off];
            entry.bytes.resize(nbytes);
            std::memcpy(entry.bytes.data(), src, nbytes);
            entry.valid_for_get = true;
            return;
        }
        bctx->write_raw(off, src, nbytes);
        std::lock_guard<std::mutex> lk(bctx->mu);
        bctx->host_shadows.erase(off);
        return;
    }
    ggml_backend_tensor_set(const_cast<ggml_tensor*>(t), src, 0, nbytes);
}

// ============================================================================
// ggml_backend_buffer_i implementation
// ============================================================================

void cv84x6_buffer_free(ggml_backend_buffer_t buffer) {
    g_buf_reg().remove(buffer);
    auto* ctx = static_cast<Cv84x6BufferContext*>(buffer->context);
    delete ctx;
    buffer->context = nullptr;
}

void* cv84x6_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<Cv84x6BufferContext*>(buffer->context);
    return reinterpret_cast<void*>(static_cast<uintptr_t>(ctx->base_addr));
}

enum ggml_status cv84x6_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor) {
    (void)buffer;
    (void)tensor;
    return GGML_STATUS_SUCCESS;
}

void cv84x6_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor,
                                 uint8_t value, size_t offset, size_t size) {
    auto* ctx = static_cast<Cv84x6BufferContext*>(buffer->context);
    uint64_t off = ctx->offset_of(tensor) + offset;
    if (size == 0) return;
    std::vector<uint8_t> zeros(std::min<size_t>(size, 4ULL * 1024ULL * 1024ULL), value);
    size_t rem = size;
    uint64_t cur = off;
    while (rem > 0) {
        size_t chunk = std::min(rem, zeros.size());
        ctx->write_raw(cur, zeros.data(), chunk);
        cur += chunk;
        rem -= chunk;
    }
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->host_shadows.erase(ctx->offset_of(tensor));
#ifdef CV84X6_ENABLE_BMLIB
        if (ctx->gdn_conv4_shadow.valid() && value == 0) {
            auto it = ctx->gdn_conv4_offsets.find(ctx->offset_of(tensor));
            if (it != ctx->gdn_conv4_offsets.end()) {
                // Zero this layer's 4-row conv state shadow
                ctx->gdn_conv4_shadow.zero();
            }
        }
#endif
    }
    ctx->clear_epoch.fetch_add(1);
}

void repack_and_upload_tensor(Cv84x6BufferContext* ctx, ggml_tensor* tensor, const uint8_t* raw_data) {
    GgmlType gt{};
    map_ggml_quant_type(tensor->type, gt);

    GgufTensorInfo info;
    info.name = tensor->name;
    info.ndim = 2;
    info.gguf_dims = {static_cast<uint64_t>(tensor->ne[0]), static_cast<uint64_t>(tensor->ne[1])};
    info.shape = {static_cast<uint64_t>(tensor->ne[1]), static_cast<uint64_t>(tensor->ne[0])};
    info.type = gt;
    info.nbytes = ggml_nbytes(tensor);
    info.data = raw_data;

    RepackOptions ropts;
    ropts.compact_q5k = true;
    ropts.compact_q6k = true;
    int n_threads = static_cast<int>(std::max<unsigned>(1u, std::min<unsigned>(8u, std::thread::hardware_concurrency())));
    Dq2PackedWeight packed = repack_tensor_to_dq2_parallel(info, n_threads, ropts);

    size_t exp_w = 0, q_rel = 0, exp_q = 0, exp_tot = 0;
    uint32_t exp_bits = 0, exp_gs = 0;
    calc_repacked_layout(tensor, exp_w, q_rel, exp_q, exp_tot, exp_bits, exp_gs);

    const uint64_t base_off = ctx->offset_of(tensor);
    ctx->write_raw(base_off, packed.weights.data(), packed.weights.size());
    ctx->write_raw(base_off + q_rel, packed.scale_zp.data(),
                   packed.scale_zp.size() * sizeof(uint32_t));

    RepackedTensorInfo meta;
    meta.w_offset = base_off;
    meta.q_offset = base_off + q_rel;
    meta.N = packed.N;
    meta.K = packed.K;
    meta.weight_bits = packed.weight_bits;
    meta.group_size = packed.group_size;
    meta.orig_type = tensor->type;
#ifndef CV84X6_ENABLE_BMLIB
    meta.host_packed = std::move(packed);
#endif
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->repacked_map[base_off] = std::move(meta);
    }
}

void cv84x6_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor,
                              const void* data, size_t offset, size_t size) {
    auto* ctx = static_cast<Cv84x6BufferContext*>(buffer->context);
    if (size == 0) return;

    const uint64_t base_off = ctx->offset_of(tensor);

    // Zero-requantization parallel repack for 2D quantized weights!
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && is_repackable_2d_weight(tensor)) {
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset == 0 && size == full_bytes) {
            repack_and_upload_tensor(ctx, tensor, static_cast<const uint8_t*>(data));
            return;
        }
        // Chunked upload fallback: accumulate until full tensor arrives
        std::vector<uint8_t> completed;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            auto& stg = ctx->partial_staging[base_off];
            if (stg.size() < full_bytes) stg.resize(full_bytes, 0);
            std::memcpy(stg.data() + offset, data, size);
            if (offset + size >= full_bytes) {
                completed = std::move(stg);
                ctx->partial_staging.erase(base_off);
            }
        }
        if (!completed.empty()) {
            repack_and_upload_tensor(ctx, tensor, completed.data());
        }
        return;
    }

    // For compute buffer inputs (positions, k_idxs, out_ids, kq_mask, inp_embd):
    // Keep a host shadow copy so graph_compute reads inputs directly in <1 us with ZERO D2S!
    const bool keep_shadow =
        (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE && offset == 0 && size <= 16ULL * 1024ULL * 1024ULL) ||
        (tensor->type == GGML_TYPE_I32 || tensor->type == GGML_TYPE_I64);
    if (keep_shadow) {
        std::lock_guard<std::mutex> lk(ctx->mu);
        auto& entry = ctx->host_shadows[base_off];
        if (entry.bytes.size() < offset + size) entry.bytes.resize(offset + size, 0);
        std::memcpy(entry.bytes.data() + offset, data, size);
        entry.valid_for_get = true;
    }

    // Upload raw bytes to ION (skip redundant S2D for tiny I32/I64 index tensors in compute buffers!)
    const bool skip_ion_upload =
        (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
         (tensor->type == GGML_TYPE_I32 || tensor->type == GGML_TYPE_I64));
    if (!skip_ion_upload) {
        ctx->write_raw(base_off + offset, data, size);
    }
}

void cv84x6_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* tensor,
                              void* data, size_t offset, size_t size) {
    auto* ctx = static_cast<Cv84x6BufferContext*>(buffer->context);
    if (size == 0) return;
    const uint64_t base_off = ctx->offset_of(tensor);
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        auto it = ctx->host_shadows.find(base_off);
        if (it != ctx->host_shadows.end() && it->second.valid_for_get &&
            offset + size <= it->second.bytes.size()) {
            std::memcpy(data, it->second.bytes.data() + offset, size);
            return;
        }
    }
    ctx->read_raw(base_off + offset, data, size);
}

bool cv84x6_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* src, ggml_tensor* dst) {
    (void)buffer;
    (void)src;
    (void)dst;
    return false; // Let ggml_backend_buffer_copy_tensor fall back to get+set
}

void cv84x6_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto* ctx = static_cast<Cv84x6BufferContext*>(buffer->context);
#ifdef CV84X6_ENABLE_BMLIB
    if (value == 0 && ctx->ion.valid()) {
        ctx->ion.zero();
    } else if (ctx->ion.valid()) {
        std::vector<uint8_t> fill(std::min<size_t>(ctx->size, 4ULL * 1024ULL * 1024ULL), value);
        size_t rem = ctx->size;
        uint64_t cur = 0;
        while (rem > 0) {
            size_t chunk = std::min(rem, fill.size());
            ctx->write_raw(cur, fill.data(), chunk);
            cur += chunk;
            rem -= chunk;
        }
    }
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->host_shadows.clear();
        if (ctx->gdn_conv4_shadow.valid()) {
            ctx->gdn_conv4_shadow.zero();
        }
    }
#else
    std::memset(ctx->host_mem.data(), value, ctx->host_mem.size());
    std::lock_guard<std::mutex> lk(ctx->mu);
    ctx->host_shadows.clear();
#endif
    ctx->clear_epoch.fetch_add(1);
}

void cv84x6_buffer_reset(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<Cv84x6BufferContext*>(buffer->context);
    std::lock_guard<std::mutex> lk(ctx->mu);
    ctx->host_shadows.clear();
}

const ggml_backend_buffer_i g_cv84x6_buffer_i = {
    /* .free_buffer   = */ cv84x6_buffer_free,
    /* .get_base      = */ cv84x6_buffer_get_base,
    /* .init_tensor   = */ cv84x6_buffer_init_tensor,
    /* .memset_tensor = */ cv84x6_buffer_memset_tensor,
    /* .set_tensor    = */ cv84x6_buffer_set_tensor,
    /* .get_tensor    = */ cv84x6_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ cv84x6_buffer_cpy_tensor,
    /* .clear         = */ cv84x6_buffer_clear,
    /* .reset         = */ cv84x6_buffer_reset,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

// ============================================================================
// ggml_backend_buffer_type_i implementation
// ============================================================================

const char* cv84x6_buft_get_name(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return "CV84X6";
}

ggml_backend_buffer_t cv84x6_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto* dev_ctx = static_cast<Cv84x6DeviceContext*>(buft->context);
    const size_t alloc_sz = align_up_sz(std::max<size_t>(size, 4096u), 4096u);
    auto* bctx = new Cv84x6BufferContext();
    bctx->dev_ctx = dev_ctx;
    bctx->size = alloc_sz;

#ifdef CV84X6_ENABLE_BMLIB
    BareRuntime* rt = dev_ctx->ensure_runtime();
    if (!rt) {
        delete bctx;
        return nullptr;
    }
    try {
        bctx->ion = rt->alloc_ion(alloc_sz);
        bctx->base_addr = bctx->ion.device_addr();
        dev_ctx->active_ion_bytes.fetch_add(bctx->ion.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[cv84x6-ggml] alloc_ion(%zu) failed: %s\n", alloc_sz, e.what());
        delete bctx;
        return nullptr;
    }
#else
    bctx->host_mem.resize(alloc_sz, 0);
    bctx->base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bctx->host_mem.data()));
#endif

    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, g_cv84x6_buffer_i, bctx, alloc_sz);
    if (!buf) {
        delete bctx;
        return nullptr;
    }
    g_buf_reg().add(buf, bctx);
    return buf;
}

size_t cv84x6_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return 4096u;
}

size_t cv84x6_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return 24ULL * 1024ULL * 1024ULL * 1024ULL; // Keep entire model in 1 contiguous ION buffer
}

size_t cv84x6_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor* tensor) {
    (void)buft;
    if (is_repackable_2d_weight(tensor)) {
        size_t w = 0, q_rel = 0, q = 0, tot = 0;
        uint32_t bits = 0, gs = 0;
        calc_repacked_layout(tensor, w, q_rel, q, tot, bits, gs);
        return std::max<size_t>(tot, ggml_nbytes(tensor));
    }
    // ggml_gallocr asserts size <= ggml_nbytes(tensor) for non-quantized ops;
    // cv84x6_buft_get_alignment() already aligns every tensor start to 4096 bytes.
    return ggml_nbytes(tensor);
}

bool cv84x6_buft_is_host(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return false;
}

// ============================================================================
// Graph-Level CMD Fusion Engine + Plan Cache + General Op Fallback
// ============================================================================

struct FusionStats {
    uint64_t graph_calls = 0;
    uint64_t llm_fused_calls = 0;
    uint64_t vit_fused_calls = 0;
    uint64_t fallback_graph_calls = 0;
    uint64_t plan_cache_hits = 0;
    uint64_t plan_cache_misses = 0;
    uint64_t multi_fullnet_launches = 0;
};

#ifdef CV84X6_ENABLE_BMLIB
struct CachedLlmPlan {
    UploadedCmdBuffer cmd;
    NeuronLayout neuron_layout;
    RopeMaskLayout rope_layout;
    uint32_t chunk_M = 1;
    uint32_t kv_bucket = 64;
    bool includes_head = false;
    uint32_t n_groups = 0;
};

struct CachedHeadPlan {
    UploadedCmdBuffer cmd;
    uint32_t M = 1;
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    uint64_t weight_hash = 0;
};

struct CachedVitPlan {
    uint64_t structural_hash = 0;
    uint32_t n_patches = 0;
    uint32_t hidden_size = 0;
    uint32_t s_pad = 0;
    uint32_t b_kv = 0;
    uint64_t act_hidden_off = 0;
    uint64_t act_out_off = 0;
    uint64_t dyn_cos_off = 0;
    uint64_t dyn_sin_off = 0;
    uint64_t dyn_tmask_off = 0;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    IonBuffer out_ion;
    UploadedCmdBuffer cmd;
    uint32_t n_groups = 0;
};
#endif

struct Cv84x6BackendContext {
    Cv84x6DeviceContext* dev_ctx = nullptr;
    bool opt_multi_proj = true;
    bool opt_fused_swiglu = true;
    bool opt_fused_res_norm = true;
    bool opt_k_outer = true;
    bool debug = false;
    bool print_stats = false;
    FusionStats stats;

#ifdef CV84X6_ENABLE_BMLIB
    // Reusable scratch ION buffers (grown on demand, freed cleanly on backend destruction)
    IonBuffer neuron_ion;
    IonBuffer rope_mask_ion;
    IonBuffer logits_ion;
    IonBuffer gdn_wy_const_ion;
    bool gdn_wy_uploaded = false;

    // Bounded LRU caches for compiled MULTI_FULLNET plans
    static constexpr size_t kMaxDecodePlans = 16;
    static constexpr size_t kMaxPrefillPlans = 16;
    std::unordered_map<uint64_t, CachedLlmPlan> decode_plans;
    std::deque<uint64_t> decode_lru;
    std::unordered_map<uint64_t, CachedLlmPlan> prefill_plans;
    std::deque<uint64_t> prefill_lru;
    // Cached GDN decode layer commands per model hash (kv_bucket-independent reuse!)
    uint64_t gdn_decode_owner_hash = 0;
    std::vector<MultiCoreCmdBuffer> gdn_decode_layers;
    // Single-slot tail prefill & output head & ViT plan caches
    uint64_t tail_prefill_key = 0;
    CachedLlmPlan tail_prefill_plan;
    CachedHeadPlan head_plan;
    CachedVitPlan vit_plan;
#endif

    // Reusable host scratch buffers (zero per-token heap churn!)
    std::vector<float> host_f32_in;
    std::vector<uint16_t> host_bf16_in;
    std::vector<uint16_t> host_bf16_out;
    std::vector<float> host_f32_out;
    std::vector<uint8_t> host_rope_buf;
    std::vector<int32_t> host_pos_buf;
    std::vector<int64_t> host_kidxs_buf;
    std::vector<int32_t> host_outids_buf;
    std::vector<float> host_freq_factors;
    std::vector<uint16_t> host_mask_f16;

    ~Cv84x6BackendContext() {
        if (print_stats) {
            std::fprintf(stderr,
                         "[cv84x6-ggml-stats] graphs=%llu llm_fused=%llu vit_fused=%llu "
                         "fallback=%llu plan_hits=%llu plan_misses=%llu multi_fullnet=%llu\n",
                         static_cast<unsigned long long>(stats.graph_calls),
                         static_cast<unsigned long long>(stats.llm_fused_calls),
                         static_cast<unsigned long long>(stats.vit_fused_calls),
                         static_cast<unsigned long long>(stats.fallback_graph_calls),
                         static_cast<unsigned long long>(stats.plan_cache_hits),
                         static_cast<unsigned long long>(stats.plan_cache_misses),
                         static_cast<unsigned long long>(stats.multi_fullnet_launches));
        }
    }
};

// ============================================================================
// General Op Fallback Executor (exact F32/F16/BF16 reference for non-fused ops)
// ============================================================================

float read_elem_as_f32(const uint8_t* ptr, ggml_type tp, size_t idx) {
    switch (tp) {
        case GGML_TYPE_F32: {
            float v = 0.0f;
            std::memcpy(&v, ptr + idx * 4u, 4u);
            return v;
        }
        case GGML_TYPE_F16: {
            uint16_t h = 0;
            std::memcpy(&h, ptr + idx * 2u, 2u);
            return f16_to_f32(h);
        }
        case GGML_TYPE_BF16: {
            uint16_t b = 0;
            std::memcpy(&b, ptr + idx * 2u, 2u);
            return bf16_to_f32(b);
        }
        default:
            return 0.0f;
    }
}

void write_elem_from_f32(uint8_t* ptr, ggml_type tp, size_t idx, float v) {
    switch (tp) {
        case GGML_TYPE_F32:
            std::memcpy(ptr + idx * 4u, &v, 4u);
            break;
        case GGML_TYPE_F16: {
            uint16_t h = f32_to_f16(v);
            std::memcpy(ptr + idx * 2u, &h, 2u);
            break;
        }
        case GGML_TYPE_BF16: {
            uint16_t b = f32_to_bf16(v);
            std::memcpy(ptr + idx * 2u, &b, 2u);
            break;
        }
        default:
            break;
    }
}

// Helper to materialize any tensor (including strided views) to a contiguous host buffer
std::vector<uint8_t> fetch_tensor_bytes(const ggml_tensor* t) {
    const ggml_tensor* base = t->view_src ? t->view_src : t;
    size_t sz = ggml_nbytes(base);
    std::vector<uint8_t> buf(sz, 0);
    if (sz > 0) {
        read_tensor_to_host(base, buf.data(), sz);
    }
    return buf;
}

std::vector<float> fetch_tensor_as_f32_flat(const ggml_tensor* t) {
    size_t ne = static_cast<size_t>(ggml_nelements(t));
    std::vector<float> out(ne, 0.0f);
    if (ne == 0) return out;

    const ggml_tensor* base = t->view_src ? t->view_src : t;
    auto* bctx = (base->buffer && !ggml_backend_buffer_is_host(base->buffer))
                     ? g_buf_reg().find(base->buffer)
                     : nullptr;

#ifndef CV84X6_ENABLE_BMLIB
    if (bctx && is_repackable_2d_weight(base)) {
        std::lock_guard<std::mutex> lk(bctx->mu);
        auto it = bctx->repacked_map.find(bctx->offset_of(base));
        if (it != bctx->repacked_map.end()) {
            return simulate_dq2_to_f32(it->second.host_packed);
        }
    }
#else
    (void)bctx;
#endif

    auto raw = fetch_tensor_bytes(t);
    const uint8_t* ptr = raw.data() + (t->view_src ? t->view_offs : 0u);

    if (ggml_is_contiguous(t)) {
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(out.data(), ptr, ne * sizeof(float));
            return out;
        }
        if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) {
            for (size_t i = 0; i < ne; ++i) out[i] = read_elem_as_f32(ptr, t->type, i);
            return out;
        }
        GgmlType gt{};
        if (map_ggml_quant_type(t->type, gt)) {
            return dequantize_raw_to_f32(ptr, ne, gt);
        }
        return out;
    }

    size_t idx = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const uint8_t* p = ptr + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    out[idx++] = read_elem_as_f32(p, t->type, 0);
                }
            }
        }
    }
    return out;
}

void store_f32_to_tensor(const ggml_tensor* t, const std::vector<float>& vals) {
    size_t ne = static_cast<size_t>(ggml_nelements(t));
    if (ne == 0) return;
    if (ggml_is_contiguous(t) && t->type == GGML_TYPE_F32) {
        write_tensor_from_host(t, vals.data(), ne * sizeof(float));
        return;
    }
    if (ggml_is_contiguous(t) && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16)) {
        std::vector<uint8_t> tmp(ne * 2u);
        for (size_t i = 0; i < ne; ++i) write_elem_from_f32(tmp.data(), t->type, i, vals[i]);
        write_tensor_from_host(t, tmp.data(), tmp.size());
        return;
    }
    // Non-contiguous view store
    const ggml_tensor* base = t->view_src ? t->view_src : t;
    auto raw = fetch_tensor_bytes(base);
    uint8_t* ptr = raw.data() + (t->view_src ? t->view_offs : 0u);
    size_t idx = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    uint8_t* p = ptr + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    write_elem_from_f32(p, t->type, 0, vals[idx++]);
                }
            }
        }
    }
    write_tensor_from_host(base, raw.data(), raw.size());
}

enum ggml_status execute_single_op_fallback(const ggml_tensor* node) {
    if (!node) return GGML_STATUS_SUCCESS;
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return GGML_STATUS_SUCCESS;

        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY: {
            auto src = fetch_tensor_as_f32_flat(node->src[0]);
            store_f32_to_tensor(node, src);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            auto a = fetch_tensor_as_f32_flat(node->src[0]);
            auto b = fetch_tensor_as_f32_flat(node->src[1]);
            const int64_t ne0 = node->ne[0], ne1 = node->ne[1], ne2 = node->ne[2], ne3 = node->ne[3];
            const int64_t b0 = node->src[1]->ne[0], b1 = node->src[1]->ne[1],
                          b2 = node->src[1]->ne[2], b3 = node->src[1]->ne[3];
            std::vector<float> out(static_cast<size_t>(ne0 * ne1 * ne2 * ne3));
            const bool is_add = (node->op == GGML_OP_ADD);
            size_t idx = 0;
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                        for (int64_t i0 = 0; i0 < ne0; ++i0) {
                            size_t bi = static_cast<size_t>((((i3 % b3) * b2 + (i2 % b2)) * b1 + (i1 % b1)) * b0 + (i0 % b0));
                            out[idx] = is_add ? (a[idx] + b[bi]) : (a[idx] * b[bi]);
                            ++idx;
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const float eps = op_param_f32(node, 0);
            const size_t D = static_cast<size_t>(node->ne[0]);
            const size_t rows = x.size() / D;
            std::vector<float> out(x.size());
            const bool is_ln = (node->op == GGML_OP_NORM);
            for (size_t r = 0; r < rows; ++r) {
                const float* xr = x.data() + r * D;
                float* yr = out.data() + r * D;
                double mean = 0.0;
                if (is_ln) {
                    for (size_t i = 0; i < D; ++i) mean += xr[i];
                    mean /= static_cast<double>(D);
                }
                double sum2 = 0.0;
                for (size_t i = 0; i < D; ++i) {
                    double d = static_cast<double>(xr[i]) - mean;
                    sum2 += d * d;
                }
                double inv = 1.0 / std::sqrt(sum2 / static_cast<double>(D) + static_cast<double>(eps));
                for (size_t i = 0; i < D; ++i) {
                    yr[i] = static_cast<float>((static_cast<double>(xr[i]) - mean) * inv);
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_L2_NORM: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const float eps = op_param_f32(node, 0);
            const size_t D = static_cast<size_t>(node->ne[0]);
            const size_t rows = x.size() / D;
            std::vector<float> out(x.size());
            for (size_t r = 0; r < rows; ++r) {
                const float* xr = x.data() + r * D;
                float* yr = out.data() + r * D;
                double sum2 = 0.0;
                for (size_t i = 0; i < D; ++i) sum2 += static_cast<double>(xr[i]) * xr[i];
                double inv = 1.0 / std::sqrt(sum2 + static_cast<double>(eps));
                for (size_t i = 0; i < D; ++i) yr[i] = static_cast<float>(xr[i] * inv);
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_UNARY: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            auto uop = ggml_get_unary_op(node);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                float v = x[i];
                switch (uop) {
                    case GGML_UNARY_OP_SILU:
                        out[i] = v / (1.0f + std::exp(-v));
                        break;
                    case GGML_UNARY_OP_SIGMOID:
                        out[i] = 1.0f / (1.0f + std::exp(-v));
                        break;
                    case GGML_UNARY_OP_SOFTPLUS:
                        out[i] = (v > 20.0f) ? v : std::log1p(std::exp(v));
                        break;
                    case GGML_UNARY_OP_GELU: {
                        constexpr float kC = 0.7978845608028654f;
                        out[i] = 0.5f * v * (1.0f + std::tanh(kC * (v + 0.044715f * v * v * v)));
                        break;
                    }
                    case GGML_UNARY_OP_GELU_ERF:
                        out[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
                        break;
                    default:
                        out[i] = v;
                        break;
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_GLU: {
            auto a = fetch_tensor_as_f32_flat(node->src[0]);
            auto b = fetch_tensor_as_f32_flat(node->src[1]);
            int32_t swapped = op_param_i32(node, 1);
            const auto& g = swapped ? b : a;
            const auto& u = swapped ? a : b;
            std::vector<float> out(g.size());
            for (size_t i = 0; i < g.size(); ++i) {
                float s = g[i] / (1.0f + std::exp(-g[i]));
                out[i] = s * u[i];
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SCALE: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const float s = op_param_f32(node, 0);
            const float b = op_param_f32(node, 1);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * s + b;
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_FILL: {
            const float val = op_param_f32(node, 0);
            const size_t ne = static_cast<size_t>(ggml_nelements(node));
            std::vector<float> out(ne, val);
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_GET_ROWS: {
            auto src = fetch_tensor_as_f32_flat(node->src[0]);
            std::vector<int32_t> idxs(static_cast<size_t>(ggml_nelements(node->src[1])));
            read_tensor_to_host(node->src[1], idxs.data(), idxs.size() * sizeof(int32_t));
            const size_t D = static_cast<size_t>(node->ne[0]);
            std::vector<float> out(idxs.size() * D, 0.0f);
            const size_t max_rows = src.size() / D;
            for (size_t r = 0; r < idxs.size(); ++r) {
                int32_t ri = idxs[r];
                if (ri >= 0 && static_cast<size_t>(ri) < max_rows) {
                    std::memcpy(out.data() + r * D, src.data() + static_cast<size_t>(ri) * D, D * sizeof(float));
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_MUL_MAT: {
            auto w = fetch_tensor_as_f32_flat(node->src[0]);
            auto x = fetch_tensor_as_f32_flat(node->src[1]);
            const size_t K = static_cast<size_t>(node->src[0]->ne[0]);
            const size_t N = static_cast<size_t>(node->src[0]->ne[1]);
            const size_t M = static_cast<size_t>(node->src[1]->ne[1]);
            std::vector<float> out(M * N, 0.0f);
            for (size_t m = 0; m < M; ++m) {
                const float* xm = x.data() + m * K;
                for (size_t n = 0; n < N; ++n) {
                    const float* wn = w.data() + n * K;
                    double acc = 0.0;
                    for (size_t k = 0; k < K; ++k) acc += static_cast<double>(xm[k]) * wn[k];
                    out[m * N + n] = static_cast<float>(acc);
                }
            }
            store_f32_to_tensor(node, out);
            return GGML_STATUS_SUCCESS;
        }

        default:
            return GGML_STATUS_SUCCESS;
    }
}

// ============================================================================
// Super-Fused 4-Core NPU Execution for MatchedLlmGraph & MatchedVitGraph
// ============================================================================

#ifdef CV84X6_ENABLE_BMLIB

uint32_t choose_kv_bucket(uint32_t max_pos_plus_1, uint32_t max_seq) {
    uint32_t need = std::max<uint32_t>(64u, align_up(max_pos_plus_1, 64u));
    // Power-of-2 buckets for small/medium KV (minimizes JIT bucket churn!)
    uint32_t b = 64u;
    while (b < need && b < 4096u) b *= 2u;
    if (b < need) b = align_up(need, 512u);
    return std::min(b, align_up(max_seq, 64u));
}

uint32_t choose_prefill_chunk(const MatchedLlmGraph& g) {
    // Match llama.cpp default ubatch=512 so an entire 512-token prefill ubatch fuses into 1 launch
    return std::min<uint32_t>(g.M, 512u);
}

bool resolve_weight_meta(const ggml_tensor* t, Cv84x6BufferContext*& out_buf,
                         RepackedTensorInfo& out_meta) {
    if (!t || !t->buffer) return false;
    out_buf = g_buf_reg().find(t->buffer);
    if (!out_buf) return false;
    uint64_t off = out_buf->offset_of(t);
    std::lock_guard<std::mutex> lk(out_buf->mu);
    auto it = out_buf->repacked_map.find(off);
    if (it == out_buf->repacked_map.end()) return false;
    out_meta = it->second;
    return true;
}

uint64_t ensure_gdn_conv_w_transposed_addr(Cv84x6BufferContext* wbuf, const ggml_tensor* conv_w,
                                           BareRuntime& rt) {
    uint64_t off = wbuf->offset_of(conv_w);
    std::lock_guard<std::mutex> lk(wbuf->mu);
    auto it = wbuf->transposed_conv_w.find(off);
    if (it != wbuf->transposed_conv_w.end()) {
        return it->second.device_addr();
    }
    // GGML ssm_conv1d.weight is [K=4, C=conv_dim] (i.e. C rows of 4 floats).
    // CV84X6 emit_gdn_core_4core expects time-major [4, conv_dim] F32!
    const uint32_t K = static_cast<uint32_t>(conv_w->ne[0]);
    const uint32_t C = static_cast<uint32_t>(conv_w->ne[1]);
    std::vector<float> raw(static_cast<size_t>(K) * C);
    wbuf->read_raw(off, raw.data(), raw.size() * sizeof(float));
    std::vector<float> tmaj(static_cast<size_t>(K) * C);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t k = 0; k < K; ++k) {
            tmaj[static_cast<size_t>(k) * C + c] = raw[static_cast<size_t>(c) * K + k];
        }
    }
    IonBuffer ib = rt.alloc_ion(tmaj.size() * sizeof(float));
    ib.upload(tmaj.data(), tmaj.size() * sizeof(float), 0);
    uint64_t addr = ib.device_addr();
    wbuf->transposed_conv_w.emplace(off, std::move(ib));
    return addr;
}

// Compile and upload an N-layer (+ optional 1-token head) MULTI_FULLNET plan!
CachedLlmPlan build_llm_plan(Cv84x6BackendContext& ctx,
                             BareRuntime& rt,
                             const MatchedLlmGraph& g,
                             uint32_t M,
                             uint32_t kv_bucket,
                             uint32_t max_seq,
                             bool fuse_head,
                             uint64_t wbuf_base,
                             uint64_t kv_buf_base,
                             uint64_t gdn_conv4_base,
                             uint64_t gdn_rec_base,
                             const std::vector<uint64_t>& gdn_conv4_layer_offs,
                             const std::vector<uint64_t>& gdn_conv_w_offs_in_wbuf_or_rel,
                             bool& out_need_gdn_conv_w_ext_tag,
                             uint64_t& out_gdn_conv_w_base) {
    (void)wbuf_base;
    (void)kv_buf_base;
    (void)gdn_conv4_base;
    (void)gdn_rec_base;
    (void)gdn_conv_w_offs_in_wbuf_or_rel;
    out_need_gdn_conv_w_ext_tag = false;
    out_gdn_conv_w_base = 0;

    // Inspect dimensions across layers
    uint32_t max_ffn = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    uint32_t gdn_nk = 0, gdn_nv = 0, gdn_hd = 0;
    bool any_attn_gate = false;
    for (const auto& l : g.layers) {
        max_ffn = std::max(max_ffn, l.ffn_size);
        if (l.is_gdn) {
            gdn_nk = l.gdn_num_k_heads;
            gdn_nv = l.gdn_num_v_heads;
            gdn_hd = l.gdn_head_dim;
        } else {
            n_heads = l.n_heads;
            n_kv_heads = l.n_kv_heads;
            head_dim = l.head_dim;
            any_attn_gate |= l.attn_output_gate;
        }
    }

    const bool alloc_gate_up = !ctx.opt_fused_swiglu;
    NeuronLayout nlayout = plan_neuron_layout(M, g.hidden_size, max_ffn,
                                              n_heads ? n_heads : 16u,
                                              n_kv_heads ? n_kv_heads : 4u,
                                              head_dim ? head_dim : 128u,
                                              any_attn_gate,
                                              gdn_nk, gdn_nv, gdn_hd,
                                              alloc_gate_up);
    uint32_t rotary_dim = head_dim ? head_dim : 128u;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && l.rope.n_dims > 0) {
            rotary_dim = static_cast<uint32_t>(l.rope.n_dims);
            break;
        }
    }
    RopeMaskLayout rlayout = plan_rope_mask_layout(M, rotary_dim, kv_bucket);

    // Build layer templates keyed by (LayerQuantSpec + structural flags) and PatchTable-patch each layer!
    struct TemplateKey {
        LayerQuantSpec q;
        bool has_q_bias = false, has_k_bias = false, has_v_bias = false, has_o_bias = false;
        bool has_qk_norm = false, attn_gate = false, rope_interleaved = false;
        uint32_t ffn_size = 0;
        bool operator==(const TemplateKey& o) const {
            return q == o.q && has_q_bias == o.has_q_bias && has_k_bias == o.has_k_bias &&
                   has_v_bias == o.has_v_bias && has_o_bias == o.has_o_bias &&
                   has_qk_norm == o.has_qk_norm && attn_gate == o.attn_gate &&
                   rope_interleaved == o.rope_interleaved && ffn_size == o.ffn_size;
        }
    };
    std::vector<std::pair<TemplateKey, MultiCoreCmdBuffer>> templates;

    auto find_or_build_template = [&](const TemplateKey& tk, const TransformerLayerConfig& tcfg)
        -> const MultiCoreCmdBuffer& {
        for (const auto& kv : templates) {
            if (kv.first == tk) return kv.second;
        }
        templates.emplace_back(tk, jit_transformer_layer_4core(tcfg));
        return templates.back().second;
    };

    const bool reuse_gdn_decode = (M == 1u && gdn_nk > 0 && ctx.gdn_decode_owner_hash == g.structural_hash &&
                                   ctx.gdn_decode_layers.size() == g.layers.size());
    std::vector<MultiCoreCmdBuffer> layer_cmds(g.layers.size());
    std::vector<const MultiCoreCmdBuffer*> cmd_ptrs;
    cmd_ptrs.reserve(g.layers.size() + (fuse_head ? 1u : 0u));

    Cv84x6BufferContext* wbuf0 = g_buf_reg().find(g.layers[0].attn_norm_w->buffer);
    Cv84x6BufferContext* kv_buf = nullptr;
    Cv84x6BufferContext* rec_buf = nullptr;
    for (const auto& l : g.layers) {
        if (!l.is_gdn && !kv_buf) kv_buf = g_buf_reg().find(l.k_cache->buffer);
        if (l.is_gdn && !rec_buf) rec_buf = g_buf_reg().find(l.gdn_ssm_states_all->buffer);
    }

    size_t gdn_idx = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.is_gdn && reuse_gdn_decode && !ctx.gdn_decode_layers[i].core(0).bdc_bytes().empty()) {
            cmd_ptrs.push_back(&ctx.gdn_decode_layers[i]);
            ++gdn_idx;
            continue;
        }

        LayerQuantSpec qs;
        qs.is_gdn = l.is_gdn;
        LayerWeightOffsets woff;
        woff.attn_norm_w = wbuf0->offset_of(l.attn_norm_w);
        woff.ffn_norm_w = wbuf0->offset_of(l.ffn_norm_w);

        Cv84x6BufferContext* tmp_b = nullptr;
        RepackedTensorInfo mi;
        auto bind_q = [&](const ggml_tensor* t, uint64_t& ow, uint64_t& oq, uint32_t& bits) {
            if (!resolve_weight_meta(t, tmp_b, mi)) {
                throw std::runtime_error("cv84x6-ggml: missing repacked weight meta");
            }
            ow = mi.w_offset;
            oq = mi.q_offset;
            bits = mi.weight_bits;
            qs.group_size = mi.group_size;
        };

        bind_q(l.w_gate, woff.gate_w, woff.gate_q, qs.gate_bits);
        bind_q(l.w_up, woff.up_w, woff.up_q, qs.up_bits);
        bind_q(l.w_down, woff.down_w, woff.down_q, qs.down_bits);

        TransformerLayerConfig tcfg;
        tcfg.M = M;
        tcfg.kv_bucket = kv_bucket;
        tcfg.max_seq = max_seq;
        tcfg.hidden_size = g.hidden_size;
        tcfg.ffn_size = l.ffn_size;
        tcfg.n_heads = n_heads ? n_heads : 16u;
        tcfg.n_kv_heads = n_kv_heads ? n_kv_heads : 4u;
        tcfg.head_dim = head_dim ? head_dim : 128u;
        tcfg.rotary_dim = rotary_dim;
        tcfg.rms_eps = l.attn_norm_eps;
        tcfg.is_gdn = l.is_gdn;
        tcfg.gdn_chunkwise_wy = true;
        tcfg.gdn_num_k_heads = l.gdn_num_k_heads;
        tcfg.gdn_num_v_heads = l.gdn_num_v_heads;
        tcfg.gdn_head_dim = l.gdn_head_dim;
        tcfg.gdn_conv_kernel = l.gdn_conv_kernel;
        tcfg.use_multi_proj = ctx.opt_multi_proj;
        tcfg.use_fused_swiglu = ctx.opt_fused_swiglu;
        tcfg.use_fused_res_norm = ctx.opt_fused_res_norm;
        tcfg.use_k_outer_resident_y = ctx.opt_k_outer;
        tcfg.neuron = nlayout;
        tcfg.rope_mask = rlayout;

        TemplateKey tk;
        tk.ffn_size = l.ffn_size;

        if (l.is_gdn) {
            bind_q(l.gdn_wqkv, woff.qkv_w, woff.qkv_q, qs.qkv_bits);
            bind_q(l.gdn_wz, woff.z_w, woff.z_q, qs.z_bits);
            bind_q(l.gdn_walpha, woff.alpha_w, woff.alpha_q, qs.alpha_bits);
            bind_q(l.gdn_wbeta, woff.beta_w, woff.beta_q, qs.beta_bits);
            bind_q(l.gdn_wout, woff.ssm_out_w, woff.ssm_out_q, qs.ssm_out_bits);
            woff.neg_a = wbuf0->offset_of(l.gdn_ssm_a);
            woff.dt_bias = wbuf0->offset_of(l.gdn_dt_bias);
            woff.ssm_norm_w = wbuf0->offset_of(l.gdn_ssm_norm);

            // conv_w is stored transposed in a dedicated ION buffer; patch its slot using Tag 16!
            uint64_t conv_w_dev = ensure_gdn_conv_w_transposed_addr(wbuf0, l.gdn_conv_w, rt);
            (void)conv_w_dev;
            woff.conv_w = 0; // Will be patched to exact absolute-or-relative address below!

            tcfg.quant = qs;
            tk.q = qs;
            const MultiCoreCmdBuffer& tmpl = find_or_build_template(tk, tcfg);
            layer_cmds[i] = tmpl;

            uint64_t conv_st_off = gdn_conv4_layer_offs[gdn_idx];
            uint64_t rec_st_off = rec_buf->offset_of(l.gdn_ssm_states_all);
            patch_gdn_layer_cmd_buffer(layer_cmds[i], woff, conv_st_off, rec_st_off);
            // Patch conv_w to its own transposed ION address using Tag 0 (direct 40-bit physical address)
            // Wait: CV84X6 hardware supports Tag 0 = raw physical address (no relocation), OR Tag 16!
            // Safer: pack all 24 transposed conv_w into ONE contiguous ION buffer (Tag 16)!
            // See caller passing gdn_conv_w_offs_in_wbuf_or_rel!
            layer_cmds[i].patch_addresses(PatchRole::Weight, /*tag=*/16u,
                                          gdn_conv_w_offs_in_wbuf_or_rel[gdn_idx], kSlotGdnConvW);
            out_need_gdn_conv_w_ext_tag = true;
            ++gdn_idx;
        } else {
            bind_q(l.wq, woff.q_w, woff.q_q, qs.q_bits);
            bind_q(l.wk, woff.k_w, woff.k_q, qs.k_bits);
            bind_q(l.wv, woff.v_w, woff.v_q, qs.v_bits);
            bind_q(l.wo, woff.o_w, woff.o_q, qs.o_bits);
            if (l.q_norm_w) woff.q_norm_w = wbuf0->offset_of(l.q_norm_w);
            if (l.k_norm_w) woff.k_norm_w = wbuf0->offset_of(l.k_norm_w);
            if (l.wq_b) woff.q_b = wbuf0->offset_of(l.wq_b);
            if (l.wk_b) woff.k_b = wbuf0->offset_of(l.wk_b);
            if (l.wv_b) woff.v_b = wbuf0->offset_of(l.wv_b);
            if (l.wo_b) woff.o_b = wbuf0->offset_of(l.wo_b);

            tcfg.has_qk_norm = (l.q_norm_w != nullptr);
            tcfg.attn_output_gate = l.attn_output_gate;
            tcfg.rope_interleaved = (l.rope.mode == GGML_ROPE_TYPE_NORMAL);
            tcfg.attn_scale = l.attn_scale;
            tcfg.has_q_bias = (l.wq_b != nullptr);
            tcfg.has_k_bias = (l.wk_b != nullptr);
            tcfg.has_v_bias = (l.wv_b != nullptr);
            tcfg.has_o_bias = (l.wo_b != nullptr);
            tcfg.quant = qs;

            tk.q = qs;
            tk.has_q_bias = tcfg.has_q_bias;
            tk.has_k_bias = tcfg.has_k_bias;
            tk.has_v_bias = tcfg.has_v_bias;
            tk.has_o_bias = tcfg.has_o_bias;
            tk.has_qk_norm = tcfg.has_qk_norm;
            tk.attn_gate = tcfg.attn_output_gate;
            tk.rope_interleaved = tcfg.rope_interleaved;

            const MultiCoreCmdBuffer& tmpl = find_or_build_template(tk, tcfg);
            layer_cmds[i] = tmpl;

            uint64_t kv_k_off = kv_buf->offset_of(l.k_cache);
            uint64_t kv_v_off = kv_buf->offset_of(l.v_cache);
            patch_layer_cmd_buffer(layer_cmds[i], woff, kv_k_off, kv_v_off);
        }

        cmd_ptrs.push_back(&layer_cmds[i]);
    }

    // Cache GDN decode layers across kv_bucket switches!
    if (M == 1u && gdn_nk > 0 && !reuse_gdn_decode) {
        ctx.gdn_decode_owner_hash = g.structural_hash;
        ctx.gdn_decode_layers.resize(g.layers.size());
        for (size_t i = 0; i < g.layers.size(); ++i) {
            if (g.layers[i].is_gdn) {
                ctx.gdn_decode_layers[i] = layer_cmds[i];
            }
        }
    }

    MultiCoreCmdBuffer head_cmd;
    if (fuse_head && g.has_output_norm && g.has_lm_head) {
        Cv84x6BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) {
            throw std::runtime_error("cv84x6-ggml: missing lm_head repacked meta");
        }
        OutputHeadConfig hc;
        hc.M = M;
        hc.hidden_size = g.hidden_size;
        hc.vocab_size = g.vocab_size;
        hc.lm_head_bits = hmeta.weight_bits;
        hc.group_size = hmeta.group_size;
        hc.rms_eps = g.output_norm_eps;
        hc.has_output_bias = (g.lm_head_b != nullptr);
        hc.tag_input = kTagActNeuron;
        hc.offset_input = nlayout.hidden;
        hc.tag_norm_tmp = kTagActNeuron;
        hc.offset_norm_tmp = nlayout.norm;
        hc.tag_head_weights = kTagLayerWeights;
        hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
        hc.offset_lm_head_w = hmeta.w_offset;
        hc.offset_lm_head_q = hmeta.q_offset;
        if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
        hc.tag_logits = kTagLogitsOut;
        hc.offset_logits = 0;
        head_cmd = jit_output_head_4core(hc);
        cmd_ptrs.push_back(&head_cmd);
    }

    CachedLlmPlan plan;
    plan.cmd = rt.upload_cmd_groups(cmd_ptrs);
    plan.neuron_layout = nlayout;
    plan.rope_layout = rlayout;
    plan.chunk_M = M;
    plan.kv_bucket = kv_bucket;
    plan.includes_head = fuse_head && g.has_output_norm && g.has_lm_head;
    plan.n_groups = static_cast<uint32_t>(cmd_ptrs.size());
    return plan;
}

enum ggml_status execute_matched_llm_graph(Cv84x6BackendContext& ctx,
                                           const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    Cv84x6BufferContext* wbuf0 = g_buf_reg().find(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    // Verify all weights reside in the same weight buffer (standard llama.cpp single-GPU allocation)
    for (const auto& l : g.layers) {
        if (l.attn_norm_w->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
        if (l.w_down->buffer != g.layers[0].attn_norm_w->buffer) return GGML_STATUS_FAILED;
    }
    if (g.has_lm_head && g.lm_head_w->buffer != g.layers[0].attn_norm_w->buffer) {
        return GGML_STATUS_FAILED;
    }

    // Find KV buffer, recurrent buffer, and first FA layer for metadata
    Cv84x6BufferContext* kv_buf = nullptr;
    Cv84x6BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_fa = nullptr;
    size_t n_gdn_layers = 0;
    uint32_t gdn_conv_dim = 0;
    for (const auto& l : g.layers) {
        if (l.is_gdn) {
            ++n_gdn_layers;
            if (!rec_buf) rec_buf = g_buf_reg().find(l.gdn_ssm_states_all->buffer);
            gdn_conv_dim = static_cast<uint32_t>(l.gdn_conv_w->ne[1]);
        } else {
            if (!first_fa) first_fa = &l;
            if (!kv_buf) kv_buf = g_buf_reg().find(l.k_cache->buffer);
        }
    }
    if (!first_fa || !kv_buf) return GGML_STATUS_FAILED;
    if (n_gdn_layers > 0 && !rec_buf) return GGML_STATUS_FAILED;

    // Read k_idxs [M] I64 to get physical KV positions!
    ctx.host_kidxs_buf.resize(g.M);
    if (!read_tensor_to_host(first_fa->k_idxs, ctx.host_kidxs_buf.data(), g.M * sizeof(int64_t))) {
        return GGML_STATUS_FAILED;
    }
    // Verify contiguous KV write [start_pos .. start_pos + M - 1]
    const int64_t kv_start = ctx.host_kidxs_buf[0];
    if (kv_start < 0) return GGML_STATUS_FAILED;
    for (uint32_t m = 1; m < g.M; ++m) {
        if (ctx.host_kidxs_buf[m] != kv_start + static_cast<int64_t>(m)) {
            return GGML_STATUS_FAILED; // Non-contiguous multi-seq handled in Stage 3
        }
    }
    const uint32_t start_pos = static_cast<uint32_t>(kv_start);
    const uint32_t max_seq = static_cast<uint32_t>(first_fa->k_cache->ne[1]);
    if (start_pos + g.M > max_seq) return GGML_STATUS_FAILED;

    // Read RoPE positions (M or 4*M for M-RoPE)
    const bool mrope_used = (first_fa->rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
    const size_t pos_elems = mrope_used ? (4u * g.M) : g.M;
    ctx.host_pos_buf.resize(pos_elems);
    if (!read_tensor_to_host(first_fa->rope.pos, ctx.host_pos_buf.data(), pos_elems * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }

    // Optional freq_factors (Llama 3.1/3.2 rope_freqs.weight)
    const float* freq_factors_ptr = nullptr;
    if (first_fa->rope.freq_factors != nullptr) {
        size_t ff_n = static_cast<size_t>(ggml_nelements(first_fa->rope.freq_factors));
        ctx.host_freq_factors.resize(ff_n);
        if (!read_tensor_to_host(first_fa->rope.freq_factors, ctx.host_freq_factors.data(),
                                 ff_n * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        freq_factors_ptr = ctx.host_freq_factors.data();
    }

    // Ensure GDN 4-row conv state shadow & packed transposed conv_w ION buffer if hybrid GDN model!
    std::vector<uint64_t> gdn_conv4_layer_offs;
    std::vector<uint64_t> gdn_conv_w_offs;
    uint64_t gdn_conv4_base = 0;
    uint64_t gdn_conv_w_base = 0;
    if (n_gdn_layers > 0) {
        const size_t per_layer_conv4 = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
        const size_t total_conv4 = n_gdn_layers * per_layer_conv4;
        {
            std::lock_guard<std::mutex> lk(rec_buf->mu);
            if (!rec_buf->gdn_conv4_shadow.valid() || rec_buf->gdn_conv4_shadow.size() < total_conv4) {
                rec_buf->gdn_conv4_shadow = rt->alloc_ion(total_conv4);
                rec_buf->gdn_conv4_shadow.zero();
            }
            // If start_pos == 0 (fresh sequence!), zero conv4 shadow to stay 100% synced with llama.cpp!
            if (start_pos == 0) {
                rec_buf->gdn_conv4_shadow.zero();
            }
            gdn_conv4_base = rec_buf->gdn_conv4_shadow.device_addr();
            size_t gi = 0;
            for (const auto& l : g.layers) {
                if (l.is_gdn) {
                    uint64_t off = gi * per_layer_conv4;
                    gdn_conv4_layer_offs.push_back(off);
                    rec_buf->gdn_conv4_offsets[rec_buf->offset_of(l.gdn_conv_states_all)] = off;
                    ++gi;
                }
            }
        }
        // Pack all GDN transposed conv_w [4, conv_dim] into one contiguous ION buffer (Tag 16)
        const uint64_t pack_key = 0xCAFEBABE00000000ULL ^ g.structural_hash;
        {
            std::lock_guard<std::mutex> lk(wbuf0->mu);
            const size_t per_w = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
            auto it = wbuf0->transposed_conv_w.find(pack_key);
            if (it == wbuf0->transposed_conv_w.end()) {
                IonBuffer packed_ib = rt->alloc_ion(n_gdn_layers * per_w);
                std::vector<float> raw(4ULL * gdn_conv_dim);
                std::vector<float> tmaj(4ULL * gdn_conv_dim);
                size_t gi = 0;
                for (const auto& l : g.layers) {
                    if (!l.is_gdn) continue;
                    wbuf0->read_raw(wbuf0->offset_of(l.gdn_conv_w), raw.data(), raw.size() * sizeof(float));
                    for (uint32_t c = 0; c < gdn_conv_dim; ++c) {
                        for (uint32_t k = 0; k < 4u; ++k) {
                            tmaj[static_cast<size_t>(k) * gdn_conv_dim + c] = raw[static_cast<size_t>(c) * 4u + k];
                        }
                    }
                    packed_ib.upload(tmaj.data(), tmaj.size() * sizeof(float), gi * per_w);
                    ++gi;
                }
                gdn_conv_w_base = packed_ib.device_addr();
                wbuf0->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
            } else {
                gdn_conv_w_base = it->second.device_addr();
            }
            for (size_t gi = 0; gi < n_gdn_layers; ++gi) {
                gdn_conv_w_offs.push_back(gi * per_w);
            }
        }
    }

    // Read input_embd [M, hidden_size] F32 and convert to BF16
    const size_t inp_elems = static_cast<size_t>(g.M) * g.hidden_size;
    ctx.host_f32_in.resize(inp_elems);
    ctx.host_bf16_in.resize(inp_elems);
    if (!read_tensor_to_host(g.input_embd, ctx.host_f32_in.data(), inp_elems * sizeof(float))) {
        return GGML_STATUS_FAILED;
    }
    f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), inp_elems);

    // Optional inp_out_ids
    ctx.host_outids_buf.clear();
    if (g.inp_out_ids != nullptr) {
        ctx.host_outids_buf.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, ctx.host_outids_buf.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }

    const uint32_t rotary_dim = (first_fa->rope.n_dims > 0)
                                    ? static_cast<uint32_t>(first_fa->rope.n_dims)
                                    : first_fa->head_dim;
    const uint32_t half_R = rotary_dim / 2u;
    const uint32_t chunk_cap = (g.M == 1u) ? 1u : choose_prefill_chunk(g);

    // Ensure neuron / rope / logits scratch ION buffers are large enough
    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
        }
    };

    // Fast Decode Path (M == 1): 1 SINGLE MULTI_FULLNET LAUNCH for ALL N layers + output_norm + lm_head!
    if (g.M == 1u && g.has_output_norm && g.has_lm_head && g.n_outputs == 1u) {
        const uint32_t kv_bucket = choose_kv_bucket(start_pos + 1u, max_seq);
        const uint64_t plan_key = g.structural_hash ^ (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL);

        CachedLlmPlan* plan = nullptr;
        auto it = ctx.decode_plans.find(plan_key);
        if (it != ctx.decode_plans.end()) {
            plan = &it->second;
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (ctx.decode_plans.size() >= Cv84x6BackendContext::kMaxDecodePlans && !ctx.decode_lru.empty()) {
                uint64_t evict = ctx.decode_lru.front();
                ctx.decode_lru.pop_front();
                ctx.decode_plans.erase(evict);
            }
            bool need_ext = false;
            uint64_t ext_base = 0;
            CachedLlmPlan built = build_llm_plan(
                ctx, *rt, g, /*M=*/1u, kv_bucket, max_seq, /*fuse_head=*/true,
                wbuf0->base_addr, kv_buf->base_addr, gdn_conv4_base,
                rec_buf ? rec_buf->base_addr : 0ULL,
                gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext, ext_base);
            auto ins = ctx.decode_plans.emplace(plan_key, std::move(built));
            ctx.decode_lru.push_back(plan_key);
            plan = &ins.first->second;
        }

        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);
        ensure_ion(ctx.logits_ion, static_cast<size_t>(g.vocab_size) * sizeof(uint16_t));

        // Upload single-token BF16 hidden state
        ctx.neuron_ion.upload(ctx.host_bf16_in.data(), g.hidden_size * sizeof(uint16_t),
                              plan->neuron_layout.hidden);

        // Fill RoPE cos/sin + causal mask for pos = start_pos
        ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
        auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
        compute_ggml_rope_cos_sin(first_fa->rope, ctx.host_pos_buf.data(), freq_factors_ptr,
                                  /*M=*/1u, first_fa->head_dim, cos_p, sin_p);
        for (uint32_t k = 0; k < kv_bucket; ++k) {
            mask_p[k] = (k <= start_pos) ? 0.0f : -1e9f;
        }
        ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);

        const uint64_t kv_write_shift = static_cast<uint64_t>(start_pos) * first_fa->head_dim * 2ULL;
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (n_gdn_layers > 0) {
            req.inputs.push_back({gdn_conv4_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            req.inputs.push_back({rec_buf->base_addr, make_tagged_addr(kTagGdnRecState, 0), 0});
            req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
        }
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        plan->cmd.fill_request(req);

        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;

        // Download BF16 logits and convert to F32 directly into logits_tensor host shadow!
        ctx.host_bf16_out.resize(g.vocab_size);
        ctx.host_f32_out.resize(g.vocab_size);
        ctx.logits_ion.download(ctx.host_bf16_out.data(), g.vocab_size * sizeof(uint16_t), 0);
        bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), g.vocab_size);
        write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(),
                               g.vocab_size * sizeof(float), /*cache_only=*/true);
        ctx.stats.llm_fused_calls++;
        return GGML_STATUS_SUCCESS;
    }

    // Prefill / Multi-Output Path (M >= 1): chunked N-layer MULTI_FULLNET + Output Head!
    std::vector<uint16_t> selected_hidden_bf16;
    const bool want_all_outputs = (g.inp_out_ids == nullptr);
    if (g.has_output_norm || g.has_lm_head) {
        selected_hidden_bf16.resize(static_cast<size_t>(g.n_outputs) * g.hidden_size, 0);
    }

    for (uint32_t c0 = 0; c0 < g.M; c0 += chunk_cap) {
        const uint32_t cur_M = std::min(chunk_cap, g.M - c0);
        const uint32_t cur_kv_start = start_pos + c0;
        const uint32_t kv_bucket = choose_kv_bucket(cur_kv_start + cur_M, max_seq);

        const uint64_t plan_key = g.structural_hash ^
                                  (static_cast<uint64_t>(cur_M) << 32) ^
                                  (static_cast<uint64_t>(kv_bucket) * 0x9e3779b97f4a7c15ULL);

        CachedLlmPlan* plan = nullptr;
        if (cur_M == chunk_cap) {
            auto it = ctx.prefill_plans.find(plan_key);
            if (it != ctx.prefill_plans.end()) {
                plan = &it->second;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                if (ctx.prefill_plans.size() >= Cv84x6BackendContext::kMaxPrefillPlans && !ctx.prefill_lru.empty()) {
                    uint64_t evict = ctx.prefill_lru.front();
                    ctx.prefill_lru.pop_front();
                    ctx.prefill_plans.erase(evict);
                }
                bool need_ext = false;
                uint64_t ext_base = 0;
                CachedLlmPlan built = build_llm_plan(
                    ctx, *rt, g, cur_M, kv_bucket, max_seq, /*fuse_head=*/false,
                    wbuf0->base_addr, kv_buf->base_addr, gdn_conv4_base,
                    rec_buf ? rec_buf->base_addr : 0ULL,
                    gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext, ext_base);
                auto ins = ctx.prefill_plans.emplace(plan_key, std::move(built));
                ctx.prefill_lru.push_back(plan_key);
                plan = &ins.first->second;
            }
        } else {
            if (ctx.tail_prefill_key == plan_key && ctx.tail_prefill_plan.n_groups > 0) {
                plan = &ctx.tail_prefill_plan;
                ctx.stats.plan_cache_hits++;
            } else {
                ctx.stats.plan_cache_misses++;
                bool need_ext = false;
                uint64_t ext_base = 0;
                ctx.tail_prefill_plan = build_llm_plan(
                    ctx, *rt, g, cur_M, kv_bucket, max_seq, /*fuse_head=*/false,
                    wbuf0->base_addr, kv_buf->base_addr, gdn_conv4_base,
                    rec_buf ? rec_buf->base_addr : 0ULL,
                    gdn_conv4_layer_offs, gdn_conv_w_offs, need_ext, ext_base);
                ctx.tail_prefill_key = plan_key;
                plan = &ctx.tail_prefill_plan;
            }
        }

        ensure_ion(ctx.neuron_ion, plan->neuron_layout.total_bytes);
        ensure_ion(ctx.rope_mask_ion, plan->rope_layout.total_bytes);

        // Upload Chunkwise WY constants into neuron_ion if GDN is present!
        if (n_gdn_layers > 0) {
            std::vector<uint8_t> wy_buf;
            fill_gdn_wy_constants(wy_buf, kGdnWyChunkSize);
            ctx.neuron_ion.upload(wy_buf.data(), wy_buf.size(), plan->neuron_layout.gdn_wy_const);
        }

        // Upload chunk BF16 hidden states
        ctx.neuron_ion.upload(ctx.host_bf16_in.data() + static_cast<size_t>(c0) * g.hidden_size,
                              static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t),
                              plan->neuron_layout.hidden);

        // Slice positions for this chunk (handle both 1D pos[M] and 4D M-RoPE pos[4*M]!)
        std::vector<int32_t> chunk_pos;
        const int32_t* chunk_pos_ptr = nullptr;
        if (!mrope_used) {
            chunk_pos_ptr = ctx.host_pos_buf.data() + c0;
        } else {
            chunk_pos.resize(4u * cur_M);
            for (uint32_t axis = 0; axis < 4u; ++axis) {
                std::memcpy(chunk_pos.data() + axis * cur_M,
                            ctx.host_pos_buf.data() + axis * g.M + c0,
                            cur_M * sizeof(int32_t));
            }
            chunk_pos_ptr = chunk_pos.data();
        }

        ctx.host_rope_buf.assign(plan->rope_layout.total_bytes, 0);
        auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.cos_off);
        auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.sin_off);
        auto* mask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + plan->rope_layout.mask_off);
        compute_ggml_rope_cos_sin(first_fa->rope, chunk_pos_ptr, freq_factors_ptr,
                                  cur_M, first_fa->head_dim, cos_p, sin_p);
        for (uint32_t m = 0; m < cur_M; ++m) {
            uint32_t abs_p = cur_kv_start + m;
            float* row = mask_p + static_cast<size_t>(m) * kv_bucket;
            for (uint32_t k = 0; k < kv_bucket; ++k) {
                row[k] = (k <= abs_p) ? 0.0f : -1e9f;
            }
        }
        ctx.rope_mask_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);

        const uint64_t kv_write_shift = static_cast<uint64_t>(cur_kv_start) * first_fa->head_dim * 2ULL;
        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvKRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr, make_tagged_addr(kTagKvVRead, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvKWrite, 0), 0});
        req.inputs.push_back({kv_buf->base_addr + kv_write_shift, make_tagged_addr(kTagKvVWrite, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (n_gdn_layers > 0) {
            req.inputs.push_back({gdn_conv4_base, make_tagged_addr(kTagGdnConvState, 0), 0});
            req.inputs.push_back({rec_buf->base_addr, make_tagged_addr(kTagGdnRecState, 0), 0});
            req.inputs.push_back({gdn_conv_w_base, make_tagged_addr(16u, 0), 0});
        }
        plan->cmd.fill_request(req);

        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;

        // Collect output hidden states belonging to this chunk!
        if (g.has_output_norm || g.has_lm_head) {
            if (want_all_outputs) {
                ctx.neuron_ion.download(
                    selected_hidden_bf16.data() + static_cast<size_t>(c0) * g.hidden_size,
                    static_cast<size_t>(cur_M) * g.hidden_size * sizeof(uint16_t),
                    plan->neuron_layout.hidden);
            } else {
                for (uint32_t oi = 0; oi < g.n_outputs; ++oi) {
                    int32_t tok = ctx.host_outids_buf[oi];
                    if (tok >= static_cast<int32_t>(c0) && tok < static_cast<int32_t>(c0 + cur_M)) {
                        uint32_t local_idx = static_cast<uint32_t>(tok) - c0;
                        ctx.neuron_ion.download(
                            selected_hidden_bf16.data() + static_cast<size_t>(oi) * g.hidden_size,
                            g.hidden_size * sizeof(uint16_t),
                            plan->neuron_layout.hidden + static_cast<size_t>(local_idx) * g.hidden_size * sizeof(uint16_t));
                    }
                }
            }
        }
    }

    // Run Output Head (output_norm + lm_head) in bounded chunks (<= 64 tokens per launch)
    if (g.has_output_norm && g.has_lm_head) {
        Cv84x6BufferContext* hb = nullptr;
        RepackedTensorInfo hmeta;
        if (!resolve_weight_meta(g.lm_head_w, hb, hmeta)) return GGML_STATUS_FAILED;

        const uint32_t head_chunk_max = 256u;
        ctx.host_f32_out.resize(static_cast<size_t>(g.n_outputs) * g.vocab_size);
        const uint64_t h_hash = g.structural_hash ^ 0x48454144ULL;

        for (uint32_t o0 = 0; o0 < g.n_outputs; o0 += head_chunk_max) {
            const uint32_t cur_o = std::min(head_chunk_max, g.n_outputs - o0);
            const size_t in_bytes = align_up_sz(static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 4096u);
            const size_t norm_off = in_bytes;
            ensure_ion(ctx.neuron_ion, in_bytes * 2u);
            ensure_ion(ctx.logits_ion, static_cast<size_t>(cur_o) * g.vocab_size * sizeof(uint16_t));

            if (ctx.head_plan.M != cur_o || ctx.head_plan.weight_hash != h_hash) {
                OutputHeadConfig hc;
                hc.M = cur_o;
                hc.hidden_size = g.hidden_size;
                hc.vocab_size = g.vocab_size;
                hc.lm_head_bits = hmeta.weight_bits;
                hc.group_size = hmeta.group_size;
                hc.rms_eps = g.output_norm_eps;
                hc.has_output_bias = (g.lm_head_b != nullptr);
                hc.tag_input = kTagActNeuron;
                hc.offset_input = 0;
                hc.tag_norm_tmp = kTagActNeuron;
                hc.offset_norm_tmp = norm_off;
                hc.tag_head_weights = kTagLayerWeights;
                hc.offset_output_norm_w = wbuf0->offset_of(g.output_norm_w);
                hc.offset_lm_head_w = hmeta.w_offset;
                hc.offset_lm_head_q = hmeta.q_offset;
                if (g.lm_head_b) hc.offset_output_b = wbuf0->offset_of(g.lm_head_b);
                hc.tag_logits = kTagLogitsOut;
                hc.offset_logits = 0;
                auto hcmd = jit_output_head_4core(hc);
                ctx.head_plan.cmd = rt->upload_cmd_buffer(hcmd, 1);
                ctx.head_plan.M = cur_o;
                ctx.head_plan.hidden_size = g.hidden_size;
                ctx.head_plan.vocab_size = g.vocab_size;
                ctx.head_plan.weight_hash = h_hash;
            }

            ctx.neuron_ion.upload(
                selected_hidden_bf16.data() + static_cast<size_t>(o0) * g.hidden_size,
                static_cast<size_t>(cur_o) * g.hidden_size * sizeof(uint16_t), 0);

            MultiFullnetRequest hreq;
            hreq.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            hreq.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
            hreq.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            ctx.head_plan.cmd.fill_request(hreq);
            rt->launch_sync(hreq);
            ctx.stats.multi_fullnet_launches++;

            ctx.host_bf16_out.resize(static_cast<size_t>(cur_o) * g.vocab_size);
            ctx.logits_ion.download(ctx.host_bf16_out.data(),
                                    ctx.host_bf16_out.size() * sizeof(uint16_t), 0);
            bf16_to_f32_vec(ctx.host_bf16_out.data(),
                            ctx.host_f32_out.data() + static_cast<size_t>(o0) * g.vocab_size,
                            ctx.host_bf16_out.size());
        }

        write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(),
                               ctx.host_f32_out.size() * sizeof(float), /*cache_only=*/true);
    }

    (void)half_R;
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

enum ggml_status execute_matched_vit_graph(Cv84x6BackendContext& ctx,
                                           const MatchedVitGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    Cv84x6BufferContext* wbuf = g_buf_reg().find(g.layers[0].qkv_w->buffer);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& l : g.layers) {
        if (l.qkv_w->buffer != g.layers[0].qkv_w->buffer) return GGML_STATUS_FAILED;
    }

    const uint32_t S = g.n_patches;
    const uint32_t H = g.hidden_size;
    const uint32_t D = g.layers[0].head_dim;
    const uint32_t n_heads = g.layers[0].n_heads;
    const uint32_t ffn = g.layers[0].ffn_size;
    const uint32_t out_tokens = g.has_merger ? (S / g.merge_factor) : S;
    const uint32_t out_dim = g.has_merger ? g.projection_dim : H;

    if (ctx.vit_plan.structural_hash != g.structural_hash || ctx.vit_plan.n_patches != S) {
        ctx.stats.plan_cache_misses++;
        uint32_t s_pad = 0, b_kv = 0;
        plan_vision_attention_scratch(S, D, s_pad, b_kv);

        uint64_t cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = cur;
            cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_qkv = alloc_bf16(static_cast<uint64_t>(S) * 3u * H);
        const uint64_t off_k_rot = alloc_bf16(static_cast<uint64_t>(n_heads) * s_pad * D);
        const uint64_t off_v_pad = alloc_bf16(static_cast<uint64_t>(n_heads) * s_pad * D);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(S) * H);
        const uint64_t off_ffn_h = alloc_bf16(static_cast<uint64_t>(S) * ffn);
        const uint64_t off_merge_h = g.has_merger
                                         ? alloc_bf16(static_cast<uint64_t>(out_tokens) * static_cast<uint32_t>(g.mm0_w->ne[1]))
                                         : 0ULL;
        const uint64_t act_total = cur;

        uint64_t dcur = 0;
        auto alloc_f32 = [&](uint64_t elems) {
            uint64_t off = dcur;
            dcur += align_up_sz(static_cast<size_t>(elems * 4ULL), 256u);
            return off;
        };
        const uint64_t off_cos = alloc_f32(static_cast<uint64_t>(S) * (D / 2u));
        const uint64_t off_sin = alloc_f32(static_cast<uint64_t>(S) * (D / 2u));
        const uint64_t off_tmask = alloc_f32(b_kv);
        const uint64_t dyn_total = align_up_sz(static_cast<size_t>(dcur), 4096u);

        // Emit all ViT blocks + optional post_ln & merger as ONE MULTI_FULLNET!
        std::vector<MultiCoreCmdBuffer> cmds;
        cmds.reserve(g.layers.size() + 1u);

        for (size_t i = 0; i < g.layers.size(); ++i) {
            const auto& l = g.layers[i];
            MultiCoreCmdBuffer cmd;
            uint16_t msg = 0x18;
            auto next_msg = [&]() -> uint16_t {
                uint16_t m = msg;
                msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
                return m;
            };
            cmd.emit_all_cores_barrier(next_msg());

            // 1. LayerNorm 1: hidden -> norm
            {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = l.ln1_eps;
                ln.has_bias = (l.ln1_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(l.ln1_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = l.ln1_b ? wbuf->offset_of(l.ln1_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = PatchRole::None;
                ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = next_msg();
                emit_layernorm_4core(cmd, ln);
            }

            // 2. QKV BF16 MatMul + Bias: norm -> qkv
            {
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = 3u * H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = off_norm;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_qkv;
                mm.tag_weight = kTagLayerWeights;
                mm.offset_weight = wbuf->offset_of(l.qkv_w);
                mm.has_bias = (l.qkv_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = l.qkv_b ? wbuf->offset_of(l.qkv_b) : 0ULL;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 3. 2D Vision RoPE + Bidirectional FlashAttention: qkv -> attn_out
            {
                VisionAttentionConfig va;
                va.S = S;
                va.n_heads = n_heads;
                va.head_dim = D;
                va.tag_act = kTagActNeuron;
                va.offset_qkv = off_qkv;
                va.offset_k_rot = off_k_rot;
                va.offset_v_pad = off_v_pad;
                va.offset_out = off_attn_out;
                va.tag_rope_mask = kTagRopeMask;
                va.offset_rope_cos = off_cos;
                va.offset_rope_sin = off_sin;
                va.offset_tail_mask = off_tmask;
                va.emit_end_barrier = true;
                va.barrier_msg_id = next_msg();
                emit_vision_attention_4core(cmd, va);
            }

            // 4. O-proj BF16 MatMul + Bias + Fused Residual Add: attn_out -> hidden
            {
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = off_attn_out;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_hidden;
                mm.tag_weight = kTagLayerWeights;
                mm.offset_weight = wbuf->offset_of(l.o_w);
                mm.has_bias = (l.o_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = l.o_b ? wbuf->offset_of(l.o_b) : 0ULL;
                mm.fuse_residual = true;
                mm.tag_residual = kTagActNeuron;
                mm.offset_residual = off_hidden;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 5. LayerNorm 2: hidden -> norm
            {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = l.ln2_eps;
                ln.has_bias = (l.ln2_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(l.ln2_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = l.ln2_b ? wbuf->offset_of(l.ln2_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = PatchRole::None;
                ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = next_msg();
                emit_layernorm_4core(cmd, ln);
            }

            // 6. FC1 BF16 MatMul + Bias + GELU: norm -> ffn_h
            {
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = H;
                mm.N = l.ffn_size;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = off_norm;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_ffn_h;
                mm.tag_weight = kTagLayerWeights;
                mm.offset_weight = wbuf->offset_of(l.fc1_w);
                mm.has_bias = (l.fc1_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = l.fc1_b ? wbuf->offset_of(l.fc1_b) : 0ULL;
                mm.post_act = l.fc1_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }

            // 7. FC2 BF16 MatMul + Bias + Fused Residual Add: ffn_h -> hidden
            {
                Bf16MatMulConfig mm;
                mm.M = S;
                mm.K = l.ffn_size;
                mm.N = H;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = off_ffn_h;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_hidden;
                mm.tag_weight = kTagLayerWeights;
                mm.offset_weight = wbuf->offset_of(l.fc2_w);
                mm.has_bias = (l.fc2_b != nullptr);
                mm.tag_bias = kTagLayerWeights;
                mm.offset_bias = l.fc2_b ? wbuf->offset_of(l.fc2_b) : 0ULL;
                mm.fuse_residual = true;
                mm.tag_residual = kTagActNeuron;
                mm.offset_residual = off_hidden;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(next_msg());
            }

            cmd.finalize();
            cmds.push_back(std::move(cmd));
        }

        // Optional Post-LN + 2x2 Spatial Merger group
        if (g.has_post_ln || g.has_merger) {
            MultiCoreCmdBuffer tail;
            tail.emit_all_cores_barrier(0x18);
            uint64_t cur_off = off_hidden;
            if (g.has_post_ln) {
                LayerNormConfig ln;
                ln.M = S;
                ln.hidden = H;
                ln.eps = g.post_ln_eps;
                ln.has_bias = (g.post_ln_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(g.post_ln_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = g.post_ln_b ? wbuf->offset_of(g.post_ln_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.weight_role = PatchRole::None;
                ln.bias_role = PatchRole::None;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = 0x19;
                emit_layernorm_4core(tail, ln);
                cur_off = off_norm;
            }
            if (g.has_merger) {
                const uint32_t merge_in_dim = H * g.merge_factor;
                const uint32_t merge_mid_dim = static_cast<uint32_t>(g.mm0_w->ne[1]);
                Bf16MatMulConfig m0;
                m0.M = out_tokens;
                m0.K = merge_in_dim;
                m0.N = merge_mid_dim;
                m0.tag_input = kTagActNeuron;
                m0.offset_input = cur_off;
                m0.tag_output = kTagActNeuron;
                m0.offset_output = off_merge_h;
                m0.tag_weight = kTagLayerWeights;
                m0.offset_weight = wbuf->offset_of(g.mm0_w);
                m0.has_bias = (g.mm0_b != nullptr);
                m0.tag_bias = kTagLayerWeights;
                m0.offset_bias = g.mm0_b ? wbuf->offset_of(g.mm0_b) : 0ULL;
                m0.post_act = g.mm0_gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
                m0.emit_barriers = false;
                emit_bf16_matmul_4core(tail, m0);
                tail.emit_all_cores_barrier(0x1A);

                Bf16MatMulConfig m1;
                m1.M = out_tokens;
                m1.K = merge_mid_dim;
                m1.N = g.projection_dim;
                m1.tag_input = kTagActNeuron;
                m1.offset_input = off_merge_h;
                m1.tag_output = kTagLogitsOut;
                m1.offset_output = 0;
                m1.tag_weight = kTagLayerWeights;
                m1.offset_weight = wbuf->offset_of(g.mm1_w);
                m1.has_bias = (g.mm1_b != nullptr);
                m1.tag_bias = kTagLayerWeights;
                m1.offset_bias = g.mm1_b ? wbuf->offset_of(g.mm1_b) : 0ULL;
                m1.emit_barriers = false;
                emit_bf16_matmul_4core(tail, m1);
                tail.emit_all_cores_barrier(0x1B);
            }
            tail.finalize();
            cmds.push_back(std::move(tail));
        }

        std::vector<const MultiCoreCmdBuffer*> ptrs;
        ptrs.reserve(cmds.size());
        for (const auto& c : cmds) ptrs.push_back(&c);

        ctx.vit_plan.structural_hash = g.structural_hash;
        ctx.vit_plan.n_patches = S;
        ctx.vit_plan.hidden_size = H;
        ctx.vit_plan.s_pad = s_pad;
        ctx.vit_plan.b_kv = b_kv;
        ctx.vit_plan.act_hidden_off = off_hidden;
        ctx.vit_plan.act_out_off = g.has_post_ln ? off_norm : off_hidden;
        ctx.vit_plan.dyn_cos_off = off_cos;
        ctx.vit_plan.dyn_sin_off = off_sin;
        ctx.vit_plan.dyn_tmask_off = off_tmask;
        ctx.vit_plan.act_ion = rt->alloc_ion(act_total);
        ctx.vit_plan.dyn_ion = rt->alloc_ion(dyn_total);
        ctx.vit_plan.out_ion = rt->alloc_ion(static_cast<size_t>(out_tokens) * out_dim * sizeof(uint16_t));
        ctx.vit_plan.cmd = rt->upload_cmd_groups(ptrs);
        ctx.vit_plan.n_groups = static_cast<uint32_t>(ptrs.size());
    } else {
        ctx.stats.plan_cache_hits++;
    }

    // Read input patches F32 -> BF16 and upload
    const size_t in_elems = static_cast<size_t>(S) * H;
    ctx.host_f32_in.resize(in_elems);
    ctx.host_bf16_in.resize(in_elems);
    if (!read_tensor_to_host(g.input_patches, ctx.host_f32_in.data(), in_elems * sizeof(float))) {
        return GGML_STATUS_FAILED;
    }
    f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), in_elems);
    ctx.vit_plan.act_ion.upload(ctx.host_bf16_in.data(), in_elems * sizeof(uint16_t),
                                ctx.vit_plan.act_hidden_off);

    // Compute exact 2D Vision RoPE cos/sin + tail mask from positions tensor
    ctx.host_pos_buf.resize(4u * S);
    if (!read_tensor_to_host(g.layers[0].rope.pos, ctx.host_pos_buf.data(), 4u * S * sizeof(int32_t))) {
        return GGML_STATUS_FAILED;
    }
    ctx.host_rope_buf.assign(ctx.vit_plan.dyn_ion.size(), 0);
    auto* cos_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + ctx.vit_plan.dyn_cos_off);
    auto* sin_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + ctx.vit_plan.dyn_sin_off);
    auto* tmask_p = reinterpret_cast<float*>(ctx.host_rope_buf.data() + ctx.vit_plan.dyn_tmask_off);
    compute_ggml_rope_cos_sin(g.layers[0].rope, ctx.host_pos_buf.data(), nullptr, S, D, cos_p, sin_p);

    const uint32_t valid_tail = S % ctx.vit_plan.b_kv;
    for (uint32_t k = 0; k < ctx.vit_plan.b_kv; ++k) {
        tmask_p[k] = (valid_tail == 0 || k < valid_tail) ? 0.0f : -1e9f;
    }
    ctx.vit_plan.dyn_ion.upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);

    // Launch ONE single MULTI_FULLNET for all 24 ViT blocks + post_ln + merger!
    MultiFullnetRequest req;
    req.inputs.push_back({ctx.vit_plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({ctx.vit_plan.dyn_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    req.outputs.push_back({ctx.vit_plan.out_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    ctx.vit_plan.cmd.fill_request(req);

    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    const size_t out_elems = static_cast<size_t>(out_tokens) * out_dim;
    ctx.host_bf16_out.resize(out_elems);
    ctx.host_f32_out.resize(out_elems);
    if (g.has_merger) {
        ctx.vit_plan.out_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
    } else {
        ctx.vit_plan.act_ion.download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t),
                                      ctx.vit_plan.act_out_off);
    }
    bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
    write_tensor_from_host(g.output_tensor, ctx.host_f32_out.data(),
                           out_elems * sizeof(float), /*cache_only=*/true);

    ctx.stats.vit_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

#endif // CV84X6_ENABLE_BMLIB

// ============================================================================
// ggml_backend_i implementation
// ============================================================================

const char* cv84x6_backend_get_name(ggml_backend_t backend) {
    (void)backend;
    return "CV84X6";
}

void cv84x6_backend_free(ggml_backend_t backend) {
    auto* ctx = static_cast<Cv84x6BackendContext*>(backend->context);
    delete ctx;
    delete backend;
}

void cv84x6_backend_synchronize(ggml_backend_t backend) {
    (void)backend;
}

enum ggml_status cv84x6_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) {
    auto* ctx = static_cast<Cv84x6BackendContext*>(backend->context);
    ctx->stats.graph_calls++;

    const int n_nodes = cgraph ? ggml_graph_n_nodes(cgraph) : 0;
    if (n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

#ifdef CV84X6_ENABLE_BMLIB
    // 1. Try generic Transformer / Hybrid-GDN LLM Graph-Level Super-Fusion
    {
        MatchedLlmGraph llm;
        if (match_transformer_llm_graph(cgraph, llm)) {
            // Execute any prefix nodes before llm.input_embd if input_embd was computed inside this split
            int prefix_end = 0;
            for (int i = 0; i < n_nodes; ++i) {
                if (ggml_graph_node(cgraph, i) == llm.input_embd) {
                    prefix_end = i + 1;
                    break;
                }
            }
            for (int i = 0; i < prefix_end; ++i) {
                auto st = execute_single_op_fallback(ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->debug && ctx->stats.llm_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED LLM graph: layers=%zu hidden=%u M=%u n_out=%u vocab=%u\n",
                             llm.layers.size(), llm.hidden_size, llm.M, llm.n_outputs, llm.vocab_size);
            }
            try {
                auto st = execute_matched_llm_graph(*ctx, llm);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused LLM execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }

    // 2. Try generic Pre-LayerNorm BF16 ViT + Merger Graph-Level Super-Fusion
    {
        MatchedVitGraph vit;
        if (match_vision_vit_graph(cgraph, vit)) {
            int prefix_end = 0;
            for (int i = 0; i < n_nodes; ++i) {
                if (ggml_graph_node(cgraph, i) == vit.input_patches) {
                    prefix_end = i + 1;
                    break;
                }
            }
            for (int i = 0; i < prefix_end; ++i) {
                auto st = execute_single_op_fallback(ggml_graph_node(cgraph, i));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (ctx->debug && ctx->stats.vit_fused_calls == 0) {
                std::fprintf(stderr,
                             "[cv84x6-ggml] FUSED ViT graph: blocks=%zu hidden=%u patches=%u merger=%d\n",
                             vit.layers.size(), vit.hidden_size, vit.n_patches, vit.has_merger ? 1 : 0);
            }
            try {
                auto st = execute_matched_vit_graph(*ctx, vit);
                if (st == GGML_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[cv84x6-ggml] fused ViT execution error: %s\n", e.what());
                return GGML_STATUS_FAILED;
            }
        }
    }
#else
    // Host mock mode: still exercise the pattern matcher to validate fusion coverage in unit tests!
    {
        MatchedLlmGraph llm;
        if (match_transformer_llm_graph(cgraph, llm)) {
            ctx->stats.llm_fused_calls++;
        } else {
            MatchedVitGraph vit;
            if (match_vision_vit_graph(cgraph, vit)) {
                ctx->stats.vit_fused_calls++;
            }
        }
    }
#endif

    // 3. Clean general-purpose op-by-op fallback for auxiliary / probe / non-fused subgraphs
    ctx->stats.fallback_graph_calls++;
    if (ctx->debug && ctx->stats.fallback_graph_calls <= 5) {
        std::fprintf(stderr, "[cv84x6-ggml] fallback graph compute: n_nodes=%d last_op=%s\n",
                     n_nodes, ggml_op_name(ggml_graph_node(cgraph, n_nodes - 1)->op));
    }
    for (int i = 0; i < n_nodes; ++i) {
        auto st = execute_single_op_fallback(ggml_graph_node(cgraph, i));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

const ggml_backend_i g_cv84x6_backend_i = {
    /* .get_name            = */ cv84x6_backend_get_name,
    /* .free                = */ cv84x6_backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ cv84x6_backend_synchronize,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ cv84x6_backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

// ============================================================================
// ggml_backend_device_i implementation
// ============================================================================

const char* cv84x6_dev_get_name(ggml_backend_dev_t dev) {
    (void)dev;
    return "CV84X6";
}

const char* cv84x6_dev_get_description(ggml_backend_dev_t dev) {
    (void)dev;
    return "Sophgo CV84X6 4-Core NPU (GGUF-JIT)";
}

void cv84x6_dev_get_memory(ggml_backend_dev_t dev, size_t* free_bytes, size_t* total_bytes) {
    auto* dev_ctx = static_cast<Cv84x6DeviceContext*>(dev->context);
#ifdef CV84X6_ENABLE_BMLIB
    BareRuntime* rt = dev_ctx->ensure_runtime();
    if (rt && rt->query_ion_memory(*free_bytes, *total_bytes)) {
        return;
    }
    *total_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t used = dev_ctx->active_ion_bytes.load();
    *free_bytes = (*total_bytes > used) ? (*total_bytes - used) : 0ULL;
#else
    (void)dev_ctx;
    *total_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    *free_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
#endif
}

enum ggml_backend_dev_type cv84x6_dev_get_type(ggml_backend_dev_t dev) {
    (void)dev;
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

void cv84x6_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name = cv84x6_dev_get_name(dev);
    props->description = cv84x6_dev_get_description(dev);
    props->type = cv84x6_dev_get_type(dev);
    props->device_id = nullptr;
    cv84x6_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async = false;
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = false;
    props->caps.mmap_support = false;
    props->caps.fast_async_host_input = false;
}

ggml_backend_buffer_type_t cv84x6_dev_get_buffer_type(ggml_backend_dev_t dev);

ggml_backend_t cv84x6_dev_init_backend(ggml_backend_dev_t dev, const char* params) {
    (void)params;
    auto* dev_ctx = static_cast<Cv84x6DeviceContext*>(dev->context);
#ifdef CV84X6_ENABLE_BMLIB
    if (!dev_ctx->ensure_runtime()) {
        return nullptr;
    }
#endif
    static const ggml_guid kCv84x6Guid = {
        0x43, 0x56, 0x38, 0x34, 0x58, 0x36, 0x4A, 0x49,
        0x54, 0x42, 0x41, 0x43, 0x4B, 0x45, 0x4E, 0x44
    };
    auto* bctx = new Cv84x6BackendContext();
    bctx->dev_ctx = dev_ctx;
    bctx->opt_multi_proj = !env_flag("CV84X6_NO_MULTI_PROJ");
    bctx->opt_fused_swiglu = !env_flag("CV84X6_NO_FUSED_SWIGLU");
    bctx->opt_fused_res_norm = !env_flag("CV84X6_NO_FUSED_RES_NORM");
    bctx->opt_k_outer = !env_flag("CV84X6_NO_K_OUTER");
    bctx->debug = env_flag("CV84X6_GGML_DEBUG");
    bctx->print_stats = env_flag("CV84X6_GGML_STATS");

    auto* backend = new ggml_backend{
        /* .guid    = */ const_cast<ggml_guid_t>(&kCv84x6Guid),
        /* .iface   = */ g_cv84x6_backend_i,
        /* .device  = */ dev,
        /* .context = */ bctx,
    };
    return backend;
}

bool cv84x6_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == cv84x6_dev_get_buffer_type(dev);
}

bool cv84x6_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    (void)dev;
    if (!op) return false;

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_FILL:
            return true;

        case GGML_OP_ADD:
        case GGML_OP_MUL:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;

        case GGML_OP_SCALE:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[0]->type == GGML_TYPE_F32;

        case GGML_OP_MUL_MAT: {
            if (!op->src[0] || !op->src[1]) return false;
            if (op->src[2] != nullptr || op->src[3] != nullptr) return false; // No ext scales
            if (op->src[1]->type != GGML_TYPE_F32) return false;
            if (op->src[0]->type == GGML_TYPE_BF16) {
                return (op->src[0]->ne[0] % 16) == 0 && (op->src[0]->ne[1] % 16) == 0;
            }
            return is_repackable_2d_weight(op->src[0]);
        }

        case GGML_OP_ROPE: {
            if (!op->src[0] || !op->src[1]) return false;
            if (op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_I32) return false;
            int32_t mode = op_param_i32(op, 2);
            int32_t n_offs = op_param_i32(op, 15);
            if (n_offs != 0) return false;
            return mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
                   mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE ||
                   mode == GGML_ROPE_TYPE_VISION;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            if (!op->src[0] || !op->src[1] || !op->src[2]) return false;
            if (op->src[4] != nullptr || op->src[5] != nullptr) return false; // No sinks / kv_rows
            float max_bias = op_param_f32(op, 1);
            float softcap = op_param_f32(op, 2);
            if (max_bias != 0.0f || softcap != 0.0f) return false;
            if (op->src[0]->ne[3] != 1) return false; // Single stream (Stage 3 adds multi-seq)
            return op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_BF16;
        }

        case GGML_OP_SET_ROWS:
            return op->src[0] && op->src[1] && op->src[2] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_I64 &&
                   (op->src[2]->type == GGML_TYPE_F16 || op->src[2]->type == GGML_TYPE_BF16 ||
                    op->src[2]->type == GGML_TYPE_F32);

        case GGML_OP_GET_ROWS:
            // Keep quantized/F16/BF16 token_embd lookup on CPU!
            // Support F32 GET_ROWS for last-layer inp_out_ids crop & GDN recurrent state gather.
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_I32;

        case GGML_OP_GLU:
            return ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU &&
                   op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;

        case GGML_OP_UNARY: {
            if (!op->src[0] || op->src[0]->type != GGML_TYPE_F32) return false;
            auto uop = ggml_get_unary_op(op);
            return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID ||
                   uop == GGML_UNARY_OP_SOFTPLUS || uop == GGML_UNARY_OP_GELU ||
                   uop == GGML_UNARY_OP_GELU_ERF;
        }

        case GGML_OP_SSM_CONV:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[1]->ne[0] == 4;

        case GGML_OP_GATED_DELTA_NET:
            return op_param_i32(op, 1) == 0 && // non-replay only
                   op->src[0] && op->src[0]->ne[0] == 128 && op->src[0]->ne[3] == 1;

        case GGML_OP_CONCAT:
            return op->type == GGML_TYPE_F32 && op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op_param_i32(op, 0) == 0;

        default:
            return false;
    }
}

bool cv84x6_dev_offload_op(ggml_backend_dev_t dev, const ggml_tensor* op) {
    (void)dev;
    if (!op) return false;
    return op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_FLASH_ATTN_EXT ||
           op->op == GGML_OP_GATED_DELTA_NET;
}

// ============================================================================
// Static Backend Registration Singletons (API v3)
// ============================================================================

Cv84x6DeviceContext& g_dev_ctx() {
    static Cv84x6DeviceContext ctx;
    return ctx;
}

ggml_backend_device& g_dev_obj();

ggml_backend_buffer_type& g_buft_obj() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ cv84x6_buft_get_name,
            /* .alloc_buffer     = */ cv84x6_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ cv84x6_buft_get_alignment,
            /* .get_max_size     = */ cv84x6_buft_get_max_size,
            /* .get_alloc_size   = */ cv84x6_buft_get_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ cv84x6_buft_is_host,
        },
        /* .device  = */ &g_dev_obj(),
        /* .context = */ &g_dev_ctx(),
    };
    return buft;
}

ggml_backend_buffer_type_t cv84x6_dev_get_buffer_type(ggml_backend_dev_t dev) {
    (void)dev;
    return &g_buft_obj();
}

const char* cv84x6_reg_get_name(ggml_backend_reg_t reg) {
    (void)reg;
    return "CV84X6";
}

size_t cv84x6_reg_get_device_count(ggml_backend_reg_t reg) {
    (void)reg;
    return 1;
}

ggml_backend_dev_t cv84x6_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    (void)reg;
    return (index == 0) ? &g_dev_obj() : nullptr;
}

ggml_backend_reg& g_reg_obj() {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface = */ {
            /* .get_name         = */ cv84x6_reg_get_name,
            /* .get_device_count = */ cv84x6_reg_get_device_count,
            /* .get_device       = */ cv84x6_reg_get_device,
            /* .get_proc_address = */ nullptr,
        },
        /* .context = */ &g_dev_ctx(),
    };
    return reg;
}

ggml_backend_device& g_dev_obj() {
    static ggml_backend_device dev = {
        /* .iface = */ {
            /* .get_name             = */ cv84x6_dev_get_name,
            /* .get_description      = */ cv84x6_dev_get_description,
            /* .get_memory           = */ cv84x6_dev_get_memory,
            /* .get_type             = */ cv84x6_dev_get_type,
            /* .get_props            = */ cv84x6_dev_get_props,
            /* .init_backend         = */ cv84x6_dev_init_backend,
            /* .get_buffer_type      = */ cv84x6_dev_get_buffer_type,
            /* .get_host_buffer_type = */ nullptr,
            /* .buffer_from_host_ptr = */ nullptr,
            /* .supports_op          = */ cv84x6_dev_supports_op,
            /* .supports_buft        = */ cv84x6_dev_supports_buft,
            /* .offload_op           = */ cv84x6_dev_offload_op,
            /* .event_new            = */ nullptr,
            /* .event_free           = */ nullptr,
            /* .event_synchronize    = */ nullptr,
        },
        /* .reg     = */ &g_reg_obj(),
        /* .context = */ &g_dev_ctx(),
    };
    return dev;
}

int cv84x6_backend_score() {
#ifdef CV84X6_ENABLE_BMLIB
    return g_dev_ctx().ensure_runtime() ? 100 : 0;
#else
    return 100;
#endif
}

} // namespace

extern "C" {

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cv84x6_reg(void) {
    return &g_reg_obj();
}

} // extern "C"

GGML_BACKEND_DL_IMPL(ggml_backend_cv84x6_reg)
GGML_BACKEND_DL_SCORE_IMPL(cv84x6_backend_score)
