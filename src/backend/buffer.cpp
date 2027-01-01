#include "audio_npu_ops.hpp"
#include "buffer.hpp"
#include "common.hpp"
#include "conversion.hpp"
#include "device.hpp"
#include "multi/sharding.hpp"
#include "recurrent_move.hpp"
#include "sd.hpp"
#include "workers.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace cv84x6::backend {

namespace {

// Track all live BufferContext* so graph_compute can resolve any tensor's buffer cleanly
struct BufferRegistry {
    std::mutex mu;
    std::unordered_map<ggml_backend_buffer_t, BufferContext*> map;

    void add(ggml_backend_buffer_t b, BufferContext* ctx) {
        std::lock_guard<std::mutex> lk(mu);
        map[b] = ctx;
    }
    void remove(ggml_backend_buffer_t b) {
        std::lock_guard<std::mutex> lk(mu);
        map.erase(b);
    }
    BufferContext* find(ggml_backend_buffer_t b) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(b);
        return (it != map.end()) ? it->second : nullptr;
    }
#ifdef CV84X6_ENABLE_BMLIB
    void clear_pending_for_backend(BackendContext* bctx_owner) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& kv : map) {
            auto* buf = kv.second;
            std::lock_guard<std::mutex> blk(buf->mu);
            for (auto it = buf->pending_logits.begin(); it != buf->pending_logits.end(); ) {
                if (it->second.backend_ctx == bctx_owner) {
                    it = buf->pending_logits.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
#endif
};

BufferRegistry& g_buf_reg() {
    static BufferRegistry reg;
    return reg;
}

} // namespace

BufferContext* find_buffer(ggml_backend_buffer_t buffer) {
    return g_buf_reg().find(buffer);
}

void register_internal_buffer(ggml_backend_buffer_t buffer, BufferContext* ctx) {
    g_buf_reg().add(buffer, ctx);
}

void unregister_internal_buffer(ggml_backend_buffer_t buffer) {
    g_buf_reg().remove(buffer);
}

#ifdef CV84X6_ENABLE_BMLIB
void clear_pending_for_backend(BackendContext* owner) {
    g_buf_reg().clear_pending_for_backend(owner);
}
#endif

namespace {
void materialize_virtual_single_backing(BufferContext* ctx);
} // namespace

BufferContext::~BufferContext() {
    multi.reset();
#ifdef CV84X6_ENABLE_BMLIB
    if (dev_ctx && ion.valid()) {
        DeviceContext* owner = (dev_ctx->is_multi_virtual && !dev_ctx->multi_sub_devs.empty())
                                   ? dev_ctx->multi_sub_devs[0].get()
                                   : dev_ctx;
        owner->active_ion_bytes.fetch_sub(ion.size());
    }
    pending_logits.clear();
    transposed_conv_w.clear();
    vit_patch_weights.clear();
    vit_pos_embd_host.clear();
    bf16_converted_weights.clear();
    half_terms.reset();
    d2t_host_cache.clear();
    moe_aux_packs.clear();
    linear_hc_packs.clear();
    loop_packs.clear();
    ple_conv_shadow.release();
    gdn_conv4_shadow.release();
    ion.release();
#endif
}

bool read_tensor_to_host(const ggml_tensor* t, void* dst, size_t nbytes) {
    if (!t || !t->data || nbytes == 0) return false;
    if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        std::memcpy(dst, t->data, nbytes);
        return true;
    }
    auto* bctx = find_buffer(t->buffer);
    if (bctx) {
        if (bctx->multi && t->buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            materialize_virtual_single_backing(bctx);
        }
        uint64_t off = bctx->offset_of(t);
#ifdef CV84X6_ENABLE_BMLIB
        const size_t rel = t->view_src ? t->view_offs : 0;
        if (try_materialize_pending_logits(bctx, off - rel, dst, rel, nbytes)) {
            return true;
        }
#endif
        {
            std::lock_guard<std::mutex> lk(bctx->mu);
            auto it = bctx->host_shadows.find(off);
            if (it != bctx->host_shadows.end() && it->second.valid_for_get &&
                it->second.bytes.size() >= nbytes) {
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

void write_tensor_from_host(const ggml_tensor* t, const void* src, size_t nbytes, bool keep_shadow) {
    if (!t || !t->data || nbytes == 0) return;
    if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        std::memcpy(t->data, src, nbytes);
        return;
    }
    auto* bctx = find_buffer(t->buffer);
    if (bctx) {
        if (bctx->multi && t->buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            materialize_virtual_single_backing(bctx);
        }
        uint64_t off = bctx->offset_of(t);
        // A scheduler copy or a device kernel may consume the bytes without
        // consulting the shadow, even for large integer index tensors.
        bctx->write_raw(off, src, nbytes);
        bctx->record_write(off, src, nbytes, keep_shadow);
        return;
    }
    ggml_backend_tensor_set(const_cast<ggml_tensor*>(t), src, 0, nbytes);
}

namespace {

void cv84x6_buffer_free(ggml_backend_buffer_t buffer) {
    sd_exec::on_buffer_freed(buffer);
#ifdef CV84X6_ENABLE_BMLIB
    audio_npu_on_buffer_freed(buffer);
#endif
    g_buf_reg().remove(buffer);
    auto* ctx = static_cast<BufferContext*>(buffer->context);
    delete ctx;
    buffer->context = nullptr;
}

void* cv84x6_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<BufferContext*>(buffer->context);
    return reinterpret_cast<void*>(static_cast<uintptr_t>(ctx->base_addr));
}

void materialize_virtual_single_backing(BufferContext* ctx) {
    if (!ctx || !ctx->multi) return;
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (!ctx->multi) return;
#ifdef CV84X6_ENABLE_BMLIB
    DeviceContext* owner = (ctx->dev_ctx && ctx->dev_ctx->is_multi_virtual &&
                            !ctx->dev_ctx->multi_sub_devs.empty())
                               ? ctx->dev_ctx->multi_sub_devs[0].get()
                               : ctx->dev_ctx;
    BareRuntime* rt = owner ? owner->ensure_runtime() : nullptr;
    if (!rt) throw std::runtime_error("cv84x6-multi: failed to init rank-0 runtime for compute buffer");
    ctx->ion = rt->alloc_ion(ctx->size);
    ctx->ion.zero();
    rt->sync_all();
    owner->active_ion_bytes.fetch_add(ctx->ion.size());
#else
    ctx->host_mem.assign(ctx->size + 4096u, 0);
    uintptr_t raw_ptr = reinterpret_cast<uintptr_t>(ctx->host_mem.data());
    uintptr_t aligned_ptr = (raw_ptr + 4095u) & ~static_cast<uintptr_t>(4095u);
    ctx->host_align_pad = static_cast<size_t>(aligned_ptr - raw_ptr);
#endif
    ctx->multi.reset();
}

ggml_status cv84x6_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor) try {
    auto* ctx = static_cast<BufferContext*>(buffer->context);
    if (ctx && ctx->multi) {
        if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            materialize_virtual_single_backing(ctx);
        } else {
            ctx->multi->usage = buffer->usage;
            ctx->multi->register_tensor(tensor, ctx->offset_of(tensor));
            return GGML_STATUS_SUCCESS;
        }
    }
#ifdef CV84X6_ENABLE_BMLIB
    if (!tensor->view_src && is_repackable_weight(tensor)) {
        std::lock_guard<std::mutex> lock(ctx->mu);
        // HC decode defaults to on-chip gather with sliced lane_major expert
        // weights; retain contiguous per-expert stride only when gather/sliced
        // is explicitly disabled via diagnostic fallback switches.
        if ((std::strstr(tensor->name, ".hc_attn_") ||
             std::strstr(tensor->name, ".ffn_gate_up_exps.")) &&
            (env_flag("CV84X6_NO_HC_GATHER") || env_flag("CV84X6_NO_HC_SLICED"))) {
            ctx->needs_expert_stride = true;
        }
        const auto key = scale_group_key(tensor);
        if (!key.empty()) ctx->scale_groups[key].offsets.push_back(ctx->offset_of(tensor));
    }
#else
    (void)buffer;
    (void)tensor;
#endif
    return GGML_STATUS_SUCCESS;
} catch (const std::bad_alloc&) {
    return GGML_STATUS_ALLOC_FAILED;
}

void cv84x6_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor, uint8_t value, size_t offset,
                                 size_t size) {
    auto* ctx = static_cast<BufferContext*>(buffer->context);
    if (size == 0) return;
    if (ctx->multi) {
        if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE || ctx->multi->registered.empty()) {
            materialize_virtual_single_backing(ctx);
        } else {
            ctx->multi->usage = buffer->usage;
            ctx->multi->memset_tensor(tensor, ctx->offset_of(tensor), value, offset, size);
            ctx->clear_epoch.fetch_add(1);
            return;
        }
    }
    uint64_t off = ctx->offset_of(tensor) + offset;
#ifdef CV84X6_ENABLE_BMLIB
    if (ctx->dev_ctx && ctx->dev_ctx->rt) {
        ctx->dev_ctx->rt->sync_if_inflight();
    }
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
        sd_exec::on_buffer_freed(buffer);
        audio_npu_on_buffer_freed(buffer);
    }
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        sd_exec::on_buffer_freed(buffer);
        audio_npu_on_buffer_freed(buffer);
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->half_terms.reset();
        ctx->bf16_converted_weights.clear();
    }
#endif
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
        ctx->invalidate_writes(off, size);
        ctx->kv_positions.clear();
#ifdef CV84X6_ENABLE_BMLIB
        if (ctx->gdn_conv4_shadow.valid() && value == 0) {
            bool cleared_slice = false;
            for (const auto& kv : ctx->gdn_conv_layouts) {
                const auto& gcl = kv.second;
                if (off >= gcl.base_off && off + size <= gcl.end_off && gcl.r_row_bytes > 0) {
                    const uint64_t rel = off - gcl.base_off;
                    if ((rel % gcl.r_row_bytes) == 0 && (size % gcl.r_row_bytes) == 0) {
                        const uint64_t row0 = rel / gcl.r_row_bytes;
                        const uint64_t cnt = size / gcl.r_row_bytes;
                        ctx->gdn_conv4_shadow.zero_range(
                            static_cast<size_t>(gcl.shadow_base_off + row0 * gcl.shadow_slot_bytes),
                            static_cast<size_t>(cnt * gcl.shadow_slot_bytes));
                        cleared_slice = true;
                    }
                    break;
                }
            }
            if (!cleared_slice) {
                auto it = ctx->gdn_conv4_offsets.find(ctx->offset_of(tensor));
                if (it != ctx->gdn_conv4_offsets.end()) {
                    // Fallback when layout map isn't registered yet: only zero whole shadow if full tensor
                    if (offset == 0 && size == ggml_nbytes(tensor)) {
                        ctx->gdn_conv4_shadow.zero();
                    }
                }
            }
        }
        if (ctx->ple_conv_shadow.valid() && value == 0) {
            for (const auto& kv : ctx->ple_conv_layouts) {
                const auto& pcl = kv.second;
                if (off >= pcl.base_off && off + size <= pcl.end_off && pcl.r_row_bytes > 0) {
                    const uint64_t rel = off - pcl.base_off;
                    if ((rel % pcl.r_row_bytes) == 0 && (size % pcl.r_row_bytes) == 0) {
                        const uint64_t row0 = rel / pcl.r_row_bytes;
                        const uint64_t cnt = size / pcl.r_row_bytes;
                        ctx->ple_conv_shadow.zero_range(
                            static_cast<size_t>(pcl.shadow_base_off + row0 * pcl.shadow_slot_bytes),
                            static_cast<size_t>(cnt * pcl.shadow_slot_bytes));
                    }
                    break;
                }
            }
        }
#endif
    }
    ctx->write_epoch.fetch_add(1, std::memory_order_relaxed);
    ctx->clear_epoch.fetch_add(1);
}

void cv84x6_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor, const void* data, size_t offset,
                              size_t size) {
    auto* ctx = static_cast<BufferContext*>(buffer->context);
    if (size == 0) return;
    ctx->write_epoch.fetch_add(1, std::memory_order_relaxed);
    if (ctx->multi) {
        if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE || ctx->multi->registered.empty()) {
            materialize_virtual_single_backing(ctx);
        } else {
            ctx->multi->usage = buffer->usage;
            if (ctx->multi->set_tensor(tensor, ctx->offset_of(tensor), data, offset, size)) {
                return;
            }
            // Chunked set_tensor on a sharded weight: accumulate in partial_staging until complete
            if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                const uint64_t base_off = ctx->offset_of(tensor);
                const size_t full_bytes = ggml_nbytes(tensor);
                std::vector<uint8_t> completed;
                {
                    std::lock_guard<std::mutex> lk(ctx->mu);
                    auto& stg = ctx->partial_staging[base_off];
                    stg.bytes.resize(full_bytes);
                    std::memcpy(stg.bytes.data() + offset, data, size);
                    size_t lo = offset, hi = offset + size;
                    auto it = stg.ranges.begin();
                    while (it != stg.ranges.end() && it->second < lo) ++it;
                    while (it != stg.ranges.end() && it->first <= hi) {
                        lo = std::min(lo, it->first);
                        hi = std::max(hi, it->second);
                        it = stg.ranges.erase(it);
                    }
                    if (lo == 0 && hi == full_bytes) {
                        completed = std::move(stg.bytes);
                        ctx->partial_staging.erase(base_off);
                    } else {
                        stg.ranges.emplace(it, lo, hi);
                    }
                }
                if (!completed.empty()) {
                    ctx->multi->set_tensor(tensor, base_off, completed.data(), 0, full_bytes);
                }
                return;
            }
            return;
        }
    }

#ifdef CV84X6_ENABLE_BMLIB
    if (ctx->dev_ctx && ctx->dev_ctx->rt) {
        ctx->dev_ctx->rt->sync_if_inflight();
    }
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
        sd_exec::on_buffer_freed(buffer);
        audio_npu_on_buffer_freed(buffer);
    }
#endif
    const uint64_t base_off = ctx->offset_of(tensor);

#ifdef CV84X6_ENABLE_BMLIB
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        sd_exec::on_buffer_freed(buffer);
        audio_npu_on_buffer_freed(buffer);
    }
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && tensor->type == GGML_TYPE_F16) {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->half_terms.reset();
        ctx->bf16_converted_weights.clear();
    }
#endif
    // Zero-requantization parallel repack for 2D & 3D quantized weights!
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && is_repackable_weight(tensor)) {
        const size_t full_bytes = ggml_nbytes(tensor);
        if (offset > full_bytes || size > full_bytes - offset) {
            throw std::out_of_range("weight upload exceeds source tensor");
        }
        if (offset == 0 && size == full_bytes) {
            {
                std::lock_guard<std::mutex> lk(ctx->mu);
                ctx->partial_staging.erase(base_off);
            }
            repack_and_upload_tensor(ctx, tensor, static_cast<const uint8_t*>(data));
            return;
        }
        // Chunked upload fallback: accumulate until full tensor arrives
        std::vector<uint8_t> completed;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            auto& stg = ctx->partial_staging[base_off];
            stg.bytes.resize(full_bytes);
            std::memcpy(stg.bytes.data() + offset, data, size);
            // The tail can arrive first. Coalesce overlapping / repeated writes
            // before committing a complete tensor to the scale eligibility check.
            size_t lo = offset, hi = offset + size;
            auto it = stg.ranges.begin();
            while (it != stg.ranges.end() && it->second < lo) ++it;
            while (it != stg.ranges.end() && it->first <= hi) {
                lo = std::min(lo, it->first);
                hi = std::max(hi, it->second);
                it = stg.ranges.erase(it);
            }
            if (lo == 0 && hi == full_bytes) {
                completed = std::move(stg.bytes);
                ctx->partial_staging.erase(base_off);
            } else {
                stg.ranges.emplace(it, lo, hi);
            }
        }
        if (!completed.empty()) {
            repack_and_upload_tensor(ctx, tensor, completed.data());
        }
        return;
    }

    // Transparent cell-major -> head-major scatter for llama-server KV prompt-cache restore
    {
        KvTensorLayout kvl{};
        bool found_kv = false;
        const uint64_t abs_off = base_off + offset;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            for (const auto& kv : ctx->kv_layouts) {
                if (abs_off >= kv.second.base_off && abs_off + size <= kv.second.end_off) {
                    kvl = kv.second;
                    ctx->kv_positions.clear();
                    ctx->clear_epoch.fetch_add(1);
                    found_kv = true;
                    break;
                }
            }
        }
        if (found_kv && kvl.n_kv_heads > 0 && kvl.head_dim > 0 && kvl.max_seq > 0) {
            const uint64_t head_bytes = static_cast<uint64_t>(kvl.head_dim) * 2ULL;
            const uint64_t cell_bytes = static_cast<uint64_t>(kvl.n_kv_heads) * head_bytes;
            const uint64_t stream_bytes = static_cast<uint64_t>(kvl.max_seq) * cell_bytes;
            const uint64_t rel = abs_off - kvl.base_off;
            if ((rel % cell_bytes) == 0 && (size % cell_bytes) == 0) {
                const uint8_t* src_ptr = static_cast<const uint8_t*>(data);
                uint64_t cur_rel = rel;
                size_t rem_cells = size / static_cast<size_t>(cell_bytes);
                std::vector<uint8_t> hbuf;
                while (rem_cells > 0) {
                    const uint64_t strm = cur_rel / stream_bytes;
                    const uint64_t c0 = (cur_rel % stream_bytes) / cell_bytes;
                    const size_t cnt = std::min<size_t>(rem_cells, static_cast<size_t>(kvl.max_seq - c0));
                    hbuf.resize(cnt * static_cast<size_t>(head_bytes));
                    for (uint32_t h = 0; h < kvl.n_kv_heads; ++h) {
                        for (size_t i = 0; i < cnt; ++i) {
                            std::memcpy(hbuf.data() + i * static_cast<size_t>(head_bytes),
                                        src_ptr + i * static_cast<size_t>(cell_bytes) +
                                            static_cast<size_t>(h) * static_cast<size_t>(head_bytes),
                                        static_cast<size_t>(head_bytes));
                        }
                        const uint64_t hm_off =
                            kvl.base_off + strm * stream_bytes +
                            (static_cast<uint64_t>(h) * kvl.max_seq + c0) * head_bytes;
                        ctx->write_raw(hm_off, hbuf.data(), hbuf.size());
                    }
                    src_ptr += cnt * static_cast<size_t>(cell_bytes);
                    cur_rel += static_cast<uint64_t>(cnt) * cell_bytes;
                    rem_cells -= cnt;
                }
                return;
            }
        }
    }

#ifdef CV84X6_ENABLE_BMLIB
    // Transparent r_l [conv_dim, 3] -> gdn_conv4_shadow [4, conv_dim] restore for Qwen3.5 prompt cache
    {
        GdnConvTensorLayout gcl{};
        bool found_gcl = false;
        const uint64_t abs_off = base_off + offset;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->gdn_conv4_shadow.valid()) {
                for (const auto& kv : ctx->gdn_conv_layouts) {
                    if (abs_off >= kv.second.base_off && abs_off + size <= kv.second.end_off) {
                        gcl = kv.second;
                        found_gcl = true;
                        break;
                    }
                }
            }
        }
        if (found_gcl && gcl.r_row_bytes > 0 && gcl.conv_dim > 0) {
            const uint64_t rel = abs_off - gcl.base_off;
            if ((rel % gcl.r_row_bytes) == 0 && (size % gcl.r_row_bytes) == 0) {
                const uint64_t row0 = rel / gcl.r_row_bytes;
                const size_t cnt = size / static_cast<size_t>(gcl.r_row_bytes);
                const uint8_t* src_b = static_cast<const uint8_t*>(data);
                std::vector<float> row4(4u * gcl.conv_dim, 0.0f);
                for (size_t i = 0; i < cnt; ++i) {
                    const float* src_f = reinterpret_cast<const float*>(src_b + i * static_cast<size_t>(gcl.r_row_bytes));
                    std::fill(row4.begin(), row4.begin() + gcl.conv_dim, 0.0f);
                    for (uint32_t ch = 0; ch < gcl.conv_dim; ++ch) {
                        row4[1u * gcl.conv_dim + ch] = src_f[static_cast<size_t>(ch) * 3u + 0u];
                        row4[2u * gcl.conv_dim + ch] = src_f[static_cast<size_t>(ch) * 3u + 1u];
                        row4[3u * gcl.conv_dim + ch] = src_f[static_cast<size_t>(ch) * 3u + 2u];
                    }
                    ctx->gdn_conv4_shadow.upload(
                        row4.data(), row4.size() * sizeof(float),
                        static_cast<size_t>(gcl.shadow_base_off + (row0 + i) * gcl.shadow_slot_bytes));
                }
                ctx->write_raw(abs_off, data, size);
                return;
            }
        }
    }

    // Transparent p_l [conv_dim, hist] -> ple_conv_shadow [hist, conv_dim] restore for context checkpoints
    {
        GdnConvTensorLayout pcl{};
        bool found_pcl = false;
        const uint64_t abs_off = base_off + offset;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->ple_conv_shadow.valid()) {
                for (const auto& kv : ctx->ple_conv_layouts) {
                    if (abs_off >= kv.second.base_off && abs_off + size <= kv.second.end_off) {
                        pcl = kv.second;
                        found_pcl = true;
                        break;
                    }
                }
            }
        }
        if (found_pcl && pcl.r_row_bytes > 0 && pcl.conv_dim > 0) {
            const uint64_t rel = abs_off - pcl.base_off;
            const uint64_t row_unit = static_cast<uint64_t>(pcl.conv_dim) * sizeof(float);
            if ((rel % pcl.r_row_bytes) == 0 && (size % pcl.r_row_bytes) == 0 &&
                (pcl.r_row_bytes % row_unit) == 0) {
                const uint32_t hist = static_cast<uint32_t>(pcl.r_row_bytes / row_unit);
                const uint64_t row0 = rel / pcl.r_row_bytes;
                const size_t cnt = size / static_cast<size_t>(pcl.r_row_bytes);
                if (hist > 0 && row0 + cnt <= pcl.n_rows) {
                    const uint8_t* src_b = static_cast<const uint8_t*>(data);
                    std::vector<float> shadow_row(static_cast<size_t>(hist) * pcl.conv_dim);
                    for (size_t i = 0; i < cnt; ++i) {
                        const float* src_f =
                            reinterpret_cast<const float*>(src_b + i * static_cast<size_t>(pcl.r_row_bytes));
                        detail::pack_ple_conv_shadow(src_f, pcl.conv_dim, hist, shadow_row.data());
                        ctx->ple_conv_shadow.upload(
                            shadow_row.data(), shadow_row.size() * sizeof(float),
                            static_cast<size_t>(pcl.shadow_base_off + (row0 + i) * pcl.shadow_slot_bytes));
                    }
                    ctx->write_raw(abs_off, data, size);
                    return;
                }
            }
        }
    }

    // Transparent F32 -> BF16 restore for GDN ssm_states_all (--cache-ram prompt-cache restore)
    {
        GdnRecTensorLayout grl{};
        bool found_grl = false;
        const uint64_t abs_off = base_off + offset;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            for (const auto& kv : ctx->gdn_rec_layouts) {
                if (abs_off >= kv.second.base_off && abs_off + size <= kv.second.end_off) {
                    grl = kv.second;
                    found_grl = true;
                    break;
                }
            }
        }
        if (found_grl && grl.r_row_bytes > 0) {
            const uint64_t rel = abs_off - grl.base_off;
            if ((rel % grl.r_row_bytes) == 0 && (size % grl.r_row_bytes) == 0) {
                const uint64_t row0 = rel / grl.r_row_bytes;
                const size_t cnt = size / static_cast<size_t>(grl.r_row_bytes);
                const size_t row_elems = static_cast<size_t>(grl.r_row_bytes / sizeof(float));
                const uint8_t* src_b = static_cast<const uint8_t*>(data);
                uint8_t* mapped = ctx->ion.is_mapped() ? static_cast<uint8_t*>(ctx->ion.map()) : nullptr;
                if (mapped) {
                    for (size_t i = 0; i < cnt; ++i) {
                        const float* src_f =
                            reinterpret_cast<const float*>(src_b + i * static_cast<size_t>(grl.r_row_bytes));
                        const uint64_t dst_off = grl.base_off + (row0 + i) * grl.r_row_bytes;
                        f32_to_bf16_vec(src_f, reinterpret_cast<uint16_t*>(mapped + dst_off), row_elems);
                        ctx->ion.flush(dst_off, row_elems * sizeof(uint16_t));
                    }
                } else {
                    std::vector<uint16_t> bf_row(row_elems);
                    for (size_t i = 0; i < cnt; ++i) {
                        const float* src_f =
                            reinterpret_cast<const float*>(src_b + i * static_cast<size_t>(grl.r_row_bytes));
                        f32_to_bf16_vec(src_f, bf_row.data(), row_elems);
                        ctx->write_raw(grl.base_off + (row0 + i) * grl.r_row_bytes,
                                       bf_row.data(), row_elems * sizeof(uint16_t));
                    }
                }
                return;
            }
        }
    }
#endif

    if (upload_profile.enabled && buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        auto t0 = std::chrono::steady_clock::now();
        ctx->write_raw(base_off + offset, data, size);
        auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        upload_profile.calls.fetch_add(1, std::memory_order_relaxed);
        upload_profile.ns.fetch_add(static_cast<uint64_t>(dt), std::memory_order_relaxed);
        upload_profile.bytes.fetch_add(size, std::memory_order_relaxed);
    } else {
        ctx->write_raw(base_off + offset, data, size);
    }
    const bool keep_shadow = offset == 0 && size == ggml_nbytes(tensor) &&
        size <= 16ULL * 1024ULL * 1024ULL && (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        tensor->type == GGML_TYPE_I32 || tensor->type == GGML_TYPE_I64);
    ctx->record_write(base_off + offset, data, size, keep_shadow);
}

void cv84x6_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* tensor, void* data, size_t offset,
                              size_t size) {
    auto* ctx = static_cast<BufferContext*>(buffer->context);
    if (size == 0) return;
    if (ctx->multi) {
        if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE || ctx->multi->registered.empty()) {
            materialize_virtual_single_backing(ctx);
        } else {
            ctx->multi->usage = buffer->usage;
            if (ctx->multi->get_tensor(tensor, ctx->offset_of(tensor), data, offset, size)) {
                return;
            }
        }
    }
    const uint64_t base_off = ctx->offset_of(tensor);
#ifdef CV84X6_ENABLE_BMLIB
    if (ctx->dev_ctx && ctx->dev_ctx->is_multi_virtual) {
        if (ctx->dev_ctx->try_materialize_pp_sync_logits(tensor, data, offset, size)) {
            return;
        }
        ctx->dev_ctx->drain_pp_async();
    }
    if (ctx->dev_ctx && ctx->dev_ctx->rt) {
        ctx->dev_ctx->rt->sync_if_inflight();
    }
    const size_t rel = tensor->view_src ? tensor->view_offs : 0;
    if (try_materialize_pending_logits(ctx, base_off - rel, data, rel + offset, size)) {
        return;
    }
#endif
    const uint64_t abs_off = base_off + offset;

    // Transparent head-major -> cell-major gather for llama-server KV prompt-cache save
    {
        KvTensorLayout kvl{};
        bool found_kv = false;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            for (const auto& kv : ctx->kv_layouts) {
                if (abs_off >= kv.second.base_off && abs_off + size <= kv.second.end_off) {
                    kvl = kv.second;
                    found_kv = true;
                    break;
                }
            }
        }
        if (found_kv && kvl.n_kv_heads > 0 && kvl.head_dim > 0 && kvl.max_seq > 0) {
            const uint64_t head_bytes = static_cast<uint64_t>(kvl.head_dim) * 2ULL;
            const uint64_t cell_bytes = static_cast<uint64_t>(kvl.n_kv_heads) * head_bytes;
            const uint64_t stream_bytes = static_cast<uint64_t>(kvl.max_seq) * cell_bytes;
            const uint64_t rel = abs_off - kvl.base_off;
            if ((rel % cell_bytes) == 0 && (size % cell_bytes) == 0) {
                uint8_t* dst_ptr = static_cast<uint8_t*>(data);
                uint64_t cur_rel = rel;
                size_t rem_cells = size / static_cast<size_t>(cell_bytes);
                std::vector<uint8_t> hbuf;
                while (rem_cells > 0) {
                    const uint64_t strm = cur_rel / stream_bytes;
                    const uint64_t c0 = (cur_rel % stream_bytes) / cell_bytes;
                    const size_t cnt = std::min<size_t>(rem_cells, static_cast<size_t>(kvl.max_seq - c0));
                    hbuf.resize(cnt * static_cast<size_t>(head_bytes));
                    for (uint32_t h = 0; h < kvl.n_kv_heads; ++h) {
                        const uint64_t hm_off =
                            kvl.base_off + strm * stream_bytes +
                            (static_cast<uint64_t>(h) * kvl.max_seq + c0) * head_bytes;
                        ctx->read_raw(hm_off, hbuf.data(), hbuf.size());
                        for (size_t i = 0; i < cnt; ++i) {
                            std::memcpy(dst_ptr + i * static_cast<size_t>(cell_bytes) +
                                            static_cast<size_t>(h) * static_cast<size_t>(head_bytes),
                                        hbuf.data() + i * static_cast<size_t>(head_bytes),
                                        static_cast<size_t>(head_bytes));
                        }
                    }
                    dst_ptr += cnt * static_cast<size_t>(cell_bytes);
                    cur_rel += static_cast<uint64_t>(cnt) * cell_bytes;
                    rem_cells -= cnt;
                }
                return;
            }
        }
    }

#ifdef CV84X6_ENABLE_BMLIB
    // Transparent gdn_conv4_shadow [4, conv_dim] -> r_l [conv_dim, 3] save for Qwen3.5 prompt cache
    {
        GdnConvTensorLayout gcl{};
        bool found_gcl = false;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->gdn_conv4_shadow.valid()) {
                for (const auto& kv : ctx->gdn_conv_layouts) {
                    if (abs_off >= kv.second.base_off && abs_off + size <= kv.second.end_off) {
                        gcl = kv.second;
                        found_gcl = true;
                        break;
                    }
                }
            }
        }
        if (found_gcl && gcl.r_row_bytes > 0 && gcl.conv_dim > 0) {
            const uint64_t rel = abs_off - gcl.base_off;
            if ((rel % gcl.r_row_bytes) == 0 && (size % gcl.r_row_bytes) == 0) {
                const uint64_t row0 = rel / gcl.r_row_bytes;
                const size_t cnt = size / static_cast<size_t>(gcl.r_row_bytes);
                uint8_t* dst_b = static_cast<uint8_t*>(data);
                std::vector<float> row3(3u * gcl.conv_dim, 0.0f);
                for (size_t i = 0; i < cnt; ++i) {
                    ctx->gdn_conv4_shadow.download(
                        row3.data(), row3.size() * sizeof(float),
                        static_cast<size_t>(gcl.shadow_base_off + (row0 + i) * gcl.shadow_slot_bytes +
                                            static_cast<uint64_t>(gcl.conv_dim) * sizeof(float)));
                    float* dst_f = reinterpret_cast<float*>(dst_b + i * static_cast<size_t>(gcl.r_row_bytes));
                    std::memset(dst_f, 0, static_cast<size_t>(gcl.r_row_bytes));
                    for (uint32_t ch = 0; ch < gcl.conv_dim; ++ch) {
                        dst_f[static_cast<size_t>(ch) * 3u + 0u] = row3[0u * gcl.conv_dim + ch];
                        dst_f[static_cast<size_t>(ch) * 3u + 1u] = row3[1u * gcl.conv_dim + ch];
                        dst_f[static_cast<size_t>(ch) * 3u + 2u] = row3[2u * gcl.conv_dim + ch];
                    }
                }
                return;
            }
        }
    }

    // Transparent ple_conv_shadow [hist, conv_dim] -> p_l [conv_dim, hist] save for context checkpoints
    {
        GdnConvTensorLayout pcl{};
        bool found_pcl = false;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->ple_conv_shadow.valid()) {
                for (const auto& kv : ctx->ple_conv_layouts) {
                    if (abs_off >= kv.second.base_off && abs_off + size <= kv.second.end_off) {
                        pcl = kv.second;
                        found_pcl = true;
                        break;
                    }
                }
            }
        }
        if (found_pcl && pcl.r_row_bytes > 0 && pcl.conv_dim > 0) {
            const uint64_t rel = abs_off - pcl.base_off;
            const uint64_t row_unit = static_cast<uint64_t>(pcl.conv_dim) * sizeof(float);
            if ((rel % pcl.r_row_bytes) == 0 && (size % pcl.r_row_bytes) == 0 &&
                (pcl.r_row_bytes % row_unit) == 0) {
                const uint32_t hist = static_cast<uint32_t>(pcl.r_row_bytes / row_unit);
                const uint64_t row0 = rel / pcl.r_row_bytes;
                const size_t cnt = size / static_cast<size_t>(pcl.r_row_bytes);
                if (hist > 0 && row0 + cnt <= pcl.n_rows) {
                    uint8_t* dst_b = static_cast<uint8_t*>(data);
                    std::vector<float> shadow_row(static_cast<size_t>(hist) * pcl.conv_dim);
                    for (size_t i = 0; i < cnt; ++i) {
                        ctx->ple_conv_shadow.download(
                            shadow_row.data(), shadow_row.size() * sizeof(float),
                            static_cast<size_t>(pcl.shadow_base_off + (row0 + i) * pcl.shadow_slot_bytes));
                        float* dst_f =
                            reinterpret_cast<float*>(dst_b + i * static_cast<size_t>(pcl.r_row_bytes));
                        detail::unpack_ple_conv_shadow(shadow_row.data(), pcl.conv_dim, hist, dst_f);
                    }
                    return;
                }
            }
        }
    }

    // Transparent BF16 -> F32 save for GDN ssm_states_all (--cache-ram prompt-cache save)
    {
        GdnRecTensorLayout grl{};
        bool found_grl = false;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            for (const auto& kv : ctx->gdn_rec_layouts) {
                if (abs_off >= kv.second.base_off && abs_off + size <= kv.second.end_off) {
                    grl = kv.second;
                    found_grl = true;
                    break;
                }
            }
        }
        if (found_grl && grl.r_row_bytes > 0) {
            const uint64_t rel = abs_off - grl.base_off;
            if ((rel % grl.r_row_bytes) == 0 && (size % grl.r_row_bytes) == 0) {
                const uint64_t row0 = rel / grl.r_row_bytes;
                const size_t cnt = size / static_cast<size_t>(grl.r_row_bytes);
                const size_t row_elems = static_cast<size_t>(grl.r_row_bytes / sizeof(float));
                uint8_t* dst_b = static_cast<uint8_t*>(data);
                const uint8_t* mapped = ctx->ion.is_mapped() ? static_cast<const uint8_t*>(ctx->ion.map()) : nullptr;
                if (mapped) {
                    for (size_t i = 0; i < cnt; ++i) {
                        const uint64_t src_off = grl.base_off + (row0 + i) * grl.r_row_bytes;
                        ctx->ion.invalidate(src_off, row_elems * sizeof(uint16_t));
                        float* dst_f =
                            reinterpret_cast<float*>(dst_b + i * static_cast<size_t>(grl.r_row_bytes));
                        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(mapped + src_off), dst_f, row_elems);
                    }
                } else {
                    std::vector<uint16_t> bf_row(row_elems);
                    for (size_t i = 0; i < cnt; ++i) {
                        ctx->read_raw(grl.base_off + (row0 + i) * grl.r_row_bytes,
                                      bf_row.data(), row_elems * sizeof(uint16_t));
                        float* dst_f =
                            reinterpret_cast<float*>(dst_b + i * static_cast<size_t>(grl.r_row_bytes));
                        bf16_to_f32_vec(bf_row.data(), dst_f, row_elems);
                    }
                }
                return;
            }
        }
    }
#endif
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        auto it = ctx->host_shadows.find(base_off);
        if (it != ctx->host_shadows.end() && it->second.valid_for_get &&
            offset + size <= it->second.bytes.size()) {
            std::memcpy(data, it->second.bytes.data() + offset, size);
            return;
        }
    }
    ctx->read_raw(abs_off, data, size);
}

} // namespace

bool cv84x6_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* src, ggml_tensor* dst) {
    (void)buffer;
    if (!src || !dst || src->type != dst->type) return false;
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) return false;
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes != ggml_nbytes(dst)) return false;
    if (nbytes == 0) return true;

    auto* sctx = (src->buffer && !ggml_backend_buffer_is_host(src->buffer)) ? find_buffer(src->buffer) : nullptr;
    auto* dctx = (dst->buffer && !ggml_backend_buffer_is_host(dst->buffer)) ? find_buffer(dst->buffer) : nullptr;
    if (!sctx || !dctx) return false;
    const uint64_t soff = sctx->offset_of(src);
    const uint64_t doff = dctx->offset_of(dst);
    if (sctx == dctx && soff < doff + nbytes && doff < soff + nbytes) return false;
#ifdef CV84X6_ENABLE_BMLIB
    const bool cross_dev = (sctx->dev_ctx != dctx->dev_ctx);
    if (!sctx->ion.valid() || !dctx->ion.valid()) return false;
    if (sctx->dev_ctx && sctx->dev_ctx->rt) sctx->dev_ctx->rt->sync_if_inflight();
    if (dctx->dev_ctx && dctx->dev_ctx->rt) dctx->dev_ctx->rt->sync_if_inflight();
    {
        // Lazy logits may still reside in another ION allocation. Let the
        // normal tensor read path materialize them outside the buffer lock.
        std::lock_guard<std::mutex> lk(sctx->mu);
        if (sctx->pending_logits.count(soff - (src->view_src ? src->view_offs : 0))) return false;
    }
    if (dst->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        sd_exec::on_buffer_freed(dst->buffer);
        audio_npu_on_buffer_freed(dst->buffer);
        std::lock_guard<std::mutex> lk(dctx->mu);
        dctx->half_terms.reset();
        dctx->bf16_converted_weights.clear();
    } else if (dst->buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
        sd_exec::on_buffer_freed(dst->buffer);
        audio_npu_on_buffer_freed(dst->buffer);
    }
    dctx->write_epoch.fetch_add(1, std::memory_order_relaxed);
    if (cross_dev) {
        static DeviceLink g_cross_dev_link;
        g_cross_dev_link.set_force_host_xfer(force_host_xfer_env());
        g_cross_dev_link.copy_d2d(dctx->ion, static_cast<size_t>(doff),
                                  sctx->ion, static_cast<size_t>(soff), nbytes);
    } else {
        dctx->ion.copy_from(sctx->ion, static_cast<size_t>(doff), static_cast<size_t>(soff), nbytes);
    }
    if (!cross_dev && sctx->gdn_conv4_shadow.valid() && dctx->gdn_conv4_shadow.valid()) {
        GdnConvTensorLayout sgcl{}, dgcl{};
        bool found_s = false, found_d = false;
        {
            std::lock_guard<std::mutex> lk(sctx->mu);
            for (const auto& kv : sctx->gdn_conv_layouts) {
                if (soff >= kv.second.base_off && soff + nbytes <= kv.second.end_off) {
                    sgcl = kv.second;
                    found_s = true;
                    break;
                }
            }
        }
        if (found_s) {
            std::lock_guard<std::mutex> lk(dctx->mu);
            for (const auto& kv : dctx->gdn_conv_layouts) {
                if (doff >= kv.second.base_off && doff + nbytes <= kv.second.end_off) {
                    dgcl = kv.second;
                    found_d = true;
                    break;
                }
            }
        }
        if (found_s && found_d && sgcl.r_row_bytes > 0 && dgcl.r_row_bytes == sgcl.r_row_bytes &&
            sgcl.shadow_slot_bytes == dgcl.shadow_slot_bytes) {
            const uint64_t srel = soff - sgcl.base_off;
            const uint64_t drel = doff - dgcl.base_off;
            if ((srel % sgcl.r_row_bytes) == 0 && (drel % dgcl.r_row_bytes) == 0 &&
                (nbytes % sgcl.r_row_bytes) == 0) {
                const uint64_t srow = srel / sgcl.r_row_bytes;
                const uint64_t drow = drel / dgcl.r_row_bytes;
                const uint64_t cnt = nbytes / sgcl.r_row_bytes;
                dctx->gdn_conv4_shadow.copy_from(
                    sctx->gdn_conv4_shadow,
                    static_cast<size_t>(dgcl.shadow_base_off + drow * dgcl.shadow_slot_bytes),
                    static_cast<size_t>(sgcl.shadow_base_off + srow * sgcl.shadow_slot_bytes),
                    static_cast<size_t>(cnt * sgcl.shadow_slot_bytes));
            }
        }
    }
    if (!cross_dev && sctx->ple_conv_shadow.valid() && dctx->ple_conv_shadow.valid()) {
        GdnConvTensorLayout spcl{}, dpcl{};
        bool found_s = false, found_d = false;
        {
            std::lock_guard<std::mutex> lk(sctx->mu);
            for (const auto& kv : sctx->ple_conv_layouts) {
                if (soff >= kv.second.base_off && soff + nbytes <= kv.second.end_off) {
                    spcl = kv.second;
                    found_s = true;
                    break;
                }
            }
        }
        if (found_s) {
            std::lock_guard<std::mutex> lk(dctx->mu);
            for (const auto& kv : dctx->ple_conv_layouts) {
                if (doff >= kv.second.base_off && doff + nbytes <= kv.second.end_off) {
                    dpcl = kv.second;
                    found_d = true;
                    break;
                }
            }
        }
        if (found_s && found_d && spcl.r_row_bytes > 0 && dpcl.r_row_bytes == spcl.r_row_bytes &&
            spcl.shadow_slot_bytes == dpcl.shadow_slot_bytes) {
            const uint64_t srel = soff - spcl.base_off;
            const uint64_t drel = doff - dpcl.base_off;
            if ((srel % spcl.r_row_bytes) == 0 && (drel % dpcl.r_row_bytes) == 0 &&
                (nbytes % spcl.r_row_bytes) == 0) {
                const uint64_t srow = srel / spcl.r_row_bytes;
                const uint64_t drow = drel / dpcl.r_row_bytes;
                const uint64_t cnt = nbytes / spcl.r_row_bytes;
                dctx->ple_conv_shadow.copy_from(
                    sctx->ple_conv_shadow,
                    static_cast<size_t>(dpcl.shadow_base_off + drow * dpcl.shadow_slot_bytes),
                    static_cast<size_t>(spcl.shadow_base_off + srow * spcl.shadow_slot_bytes),
                    static_cast<size_t>(cnt * spcl.shadow_slot_bytes));
            }
        }
    }
    if (dctx->dev_ctx) {
        if (BareRuntime* rt = dctx->dev_ctx->ensure_runtime()) {
            rt->sync_all();
        }
    }
#else
    std::memcpy(dctx->host_mem.data() + dctx->host_align_pad + doff,
                sctx->host_mem.data() + sctx->host_align_pad + soff, nbytes);
#endif
    {
        std::lock_guard<std::mutex> lk(dctx->mu);
        dctx->invalidate_writes(doff, nbytes);
        dctx->kv_positions.clear();
        dctx->clear_epoch.fetch_add(1);
    }
    return true;
}

namespace {

void cv84x6_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto* ctx = static_cast<BufferContext*>(buffer->context);
    if (ctx->multi) {
        if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE || ctx->multi->registered.empty()) {
            materialize_virtual_single_backing(ctx);
        } else {
            ctx->multi->usage = buffer->usage;
            ctx->multi->clear(value);
            ctx->clear_epoch.fetch_add(1);
            return;
        }
    }
#ifdef CV84X6_ENABLE_BMLIB
    if (ctx->dev_ctx && ctx->dev_ctx->rt) {
        ctx->dev_ctx->rt->sync_if_inflight();
    }
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
        sd_exec::on_buffer_freed(buffer);
        audio_npu_on_buffer_freed(buffer);
    }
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
        ctx->pending_logits.clear();
        ctx->half_terms.reset();
        ctx->bf16_converted_weights.clear();
        ctx->kv_positions.clear();
        if (ctx->gdn_conv4_shadow.valid()) {
            ctx->gdn_conv4_shadow.zero();
        }
        if (ctx->ple_conv_shadow.valid()) {
            ctx->ple_conv_shadow.zero();
        }
    }
#else
    std::memset(ctx->host_mem.data(), value, ctx->host_mem.size());
    std::lock_guard<std::mutex> lk(ctx->mu);
    ctx->host_shadows.clear();
#endif
    ctx->write_epoch.fetch_add(1, std::memory_order_relaxed);
    ctx->clear_epoch.fetch_add(1);
}

void cv84x6_buffer_reset(ggml_backend_buffer_t buffer) {
    auto* ctx = static_cast<BufferContext*>(buffer->context);
    if (ctx->multi) {
        ctx->multi->reset();
        return;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    ctx->host_shadows.clear();
#ifdef CV84X6_ENABLE_BMLIB
    ctx->pending_logits.clear();
#endif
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
#if GGML_BACKEND_API_VERSION >= 3
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
#endif
};

} // namespace

// ============================================================================
// ggml_backend_buffer_type_i implementation
// ============================================================================

const char* cv84x6_buft_get_name(ggml_backend_buffer_type_t buft) {
    if (buft && buft->context) {
        return static_cast<DeviceContext*>(buft->context)->name.c_str();
    }
    return "CV84X6";
}

ggml_backend_buffer_t cv84x6_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) try {
    auto* dev_ctx = static_cast<DeviceContext*>(buft->context);
    if (size > std::numeric_limits<size_t>::max() - 8191u) return nullptr;
    const size_t alloc_sz = align_up_sz(std::max<size_t>(size, 4096u), 4096u);
    auto bctx = std::make_unique<BufferContext>();
    bctx->size = alloc_sz;

    if (dev_ctx && dev_ctx->is_multi_virtual && !dev_ctx->multi_sub_devs.empty()) {
        static std::atomic<uint64_t> g_virt_buf_id{1u};
        const uint64_t vid = g_virt_buf_id.fetch_add(1u, std::memory_order_relaxed);
        bctx->base_addr = 0x800000000000ULL + (vid << 36);
        bctx->multi = std::make_unique<MultiBufferState>(
            dev_ctx, GGML_BACKEND_BUFFER_USAGE_ANY, dev_ctx->multi_mode,
            env_flag("CV84X6_TP_FFN_ONLY"));
        bctx->dev_ctx = dev_ctx;
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
            ggml_backend_buffer_init(buft, g_cv84x6_buffer_i, bctx.get(), alloc_sz), ggml_backend_buffer_free);
        if (!buf) return nullptr;
        auto* context = bctx.release();
        g_buf_reg().add(buf.get(), context);
        return buf.release();
    }

#ifdef CV84X6_ENABLE_BMLIB
    BareRuntime* rt = dev_ctx->ensure_runtime();
    if (!rt) return nullptr;
    bctx->ion = rt->alloc_ion(alloc_sz);
    bctx->ion.zero();
    rt->sync_all();
    bctx->base_addr = bctx->ion.device_addr();
    dev_ctx->active_ion_bytes.fetch_add(bctx->ion.size());
#else
    bctx->host_mem.resize(alloc_sz + 4096u, 0);
    uintptr_t raw_ptr = reinterpret_cast<uintptr_t>(bctx->host_mem.data());
    uintptr_t aligned_ptr = (raw_ptr + 4095u) & ~static_cast<uintptr_t>(4095u);
    bctx->host_align_pad = static_cast<size_t>(aligned_ptr - raw_ptr);
    bctx->base_addr = static_cast<uint64_t>(aligned_ptr);
#endif
    // The destructor decrements the device counter only after it was charged.
    bctx->dev_ctx = dev_ctx;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_buffer_init(buft, g_cv84x6_buffer_i, bctx.get(), alloc_sz), ggml_backend_buffer_free);
    if (!buf) return nullptr;
    auto* context = bctx.release(); // now owned by buf, even if registry insertion throws
    g_buf_reg().add(buf.get(), context);
    return buf.release();
} catch (const std::exception& e) {
    std::fprintf(stderr, "[cv84x6-ggml] buffer allocation (%zu) failed: %s\n", size, e.what());
    return nullptr;
}

size_t cv84x6_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return 4096u;
}

size_t cv84x6_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    if (buft && buft->context) {
        auto* dev_ctx = static_cast<DeviceContext*>(buft->context);
        if (dev_ctx->is_multi_virtual && !dev_ctx->multi_sub_devs.empty()) {
            return 28ULL * 1024ULL * 1024ULL * 1024ULL * dev_ctx->multi_sub_devs.size();
        }
#ifdef CV84X6_ENABLE_BMLIB
        std::vector<IonHeapStat> heaps;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(dev_ctx->mu);
            if (dev_ctx->rt) {
                ok = dev_ctx->rt->query_ion_heaps(heaps);
            } else {
                ok = query_device_ion_heaps(dev_ctx->dev_id, heaps);
            }
        }
        if (ok && !heaps.empty()) {
            size_t max_heap = 0;
            for (const auto& hp : heaps) {
                max_heap = std::max(max_heap, hp.total_bytes);
            }
            // When multiple ION heaps are active (e.g. TPU heap 0 + VPP heap 1), cap each
            // single buffer just below the largest heap (64 MiB alignment margin) so models
            // fitting in heap 0 (e.g. 23.6 GiB on a 23.75 GiB TPU heap) stay contiguous while
            // KV/compute/scratch and larger models overflow cleanly into heap 1.
            if (heaps.size() >= 2u && max_heap > (4ULL << 30)) {
                return max_heap - (64ULL << 20);
            }
            if (max_heap > (28ULL << 30)) {
                return max_heap - (1ULL << 30);
            }
        }
#endif
    }
    return 28ULL * 1024ULL * 1024ULL * 1024ULL; // Keep entire 35B MoE model in 1 contiguous ION buffer
}

size_t cv84x6_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor* tensor) {
    (void)buft;
    if (is_repackable_weight(tensor)) {
        size_t w = 0, q_rel = 0, q = 0, stride = 0, tot = 0;
        uint32_t bits = 0, gs = 0;
        calc_repacked_layout(tensor, w, q_rel, q, stride, tot, bits, gs);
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

} // namespace cv84x6::backend
