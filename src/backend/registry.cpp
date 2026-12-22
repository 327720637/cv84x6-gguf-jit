#include "registry.hpp"
#include "buffer.hpp"
#include "capabilities.hpp"
#include "context.hpp"
#include "dispatch.hpp"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdio>
#include <memory>

namespace cv84x6::backend {

namespace {

const char* cv84x6_backend_get_name(ggml_backend_t backend) {
    (void)backend;
    return "CV84X6";
}

void cv84x6_backend_free(ggml_backend_t backend) {
    auto* ctx = static_cast<BackendContext*>(backend->context);
    delete ctx;
    delete backend;
}

void cv84x6_backend_synchronize(ggml_backend_t backend) {
#ifdef CV84X6_ENABLE_BMLIB
    if (backend && backend->context) {
        auto* bctx = static_cast<BackendContext*>(backend->context);
        if (bctx->dev_ctx && bctx->dev_ctx->rt) {
            bctx->dev_ctx->rt->sync_if_inflight();
        }
    }
#else
    (void)backend;
#endif
}

struct Cv84x6Event {
    std::atomic<uint64_t> seq{0};
};

ggml_backend_event_t cv84x6_dev_event_new(ggml_backend_dev_t dev) try {
    auto* ev = new ggml_backend_event{
        /* .device  = */ dev,
        /* .context = */ new Cv84x6Event{},
    };
    return ev;
} catch (const std::bad_alloc&) {
    return nullptr;
}

void cv84x6_dev_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    (void)dev;
    if (!event) return;
    delete static_cast<Cv84x6Event*>(event->context);
    delete event;
}

void cv84x6_dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    (void)event;
#ifdef CV84X6_ENABLE_BMLIB
    if (dev && dev->context) {
        auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
        if (BareRuntime* rt = dev_ctx->ensure_runtime()) {
            rt->sync_all();
        }
    }
#else
    (void)dev;
#endif
}

void cv84x6_backend_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    if (event && event->context) {
        static_cast<Cv84x6Event*>(event->context)->seq.fetch_add(1u, std::memory_order_release);
    }
#ifdef CV84X6_ENABLE_BMLIB
    if (backend && backend->context) {
        auto* bctx = static_cast<BackendContext*>(backend->context);
        if (bctx->dev_ctx) {
            if (BareRuntime* rt = bctx->dev_ctx->ensure_runtime()) {
                rt->sync_all();
            }
        }
    }
#else
    (void)backend;
#endif
}

void cv84x6_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    if (event && event->context) {
        (void)static_cast<Cv84x6Event*>(event->context)->seq.load(std::memory_order_acquire);
    }
#ifdef CV84X6_ENABLE_BMLIB
    if (backend && backend->context) {
        auto* bctx = static_cast<BackendContext*>(backend->context);
        if (bctx->dev_ctx) {
            if (BareRuntime* rt = bctx->dev_ctx->ensure_runtime()) {
                rt->sync_all();
            }
        }
    }
#else
    (void)backend;
#endif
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
    /* .event_record        = */ cv84x6_backend_event_record,
    /* .event_wait          = */ cv84x6_backend_event_wait,
    /* .graph_optimize      = */ nullptr,
#if GGML_BACKEND_API_VERSION >= 4
    /* .event_query         = */ nullptr,
    /* .ordered_execution   = */ false,
    /* .device_event_wait   = */ false,
#endif
};

// ============================================================================
// ggml_backend_device_i implementation
// ============================================================================

const char* cv84x6_dev_get_name(ggml_backend_dev_t dev) {
    (void)dev;
    return "CV84X6";
}

const char* cv84x6_dev_get_description(ggml_backend_dev_t dev) {
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
    return dev_ctx->description();
}

void cv84x6_dev_get_memory(ggml_backend_dev_t dev, size_t* free_bytes, size_t* total_bytes) {
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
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
    props->caps.events = true;
    props->caps.mmap_support = true;
#if GGML_BACKEND_API_VERSION < 4
    props->caps.fast_async_host_input = false;
#endif
}

ggml_backend_buffer_type_t cv84x6_dev_get_buffer_type(ggml_backend_dev_t dev);

ggml_backend_t cv84x6_dev_init_backend(ggml_backend_dev_t dev, const char* params) try {
    (void)params;
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
#ifdef CV84X6_ENABLE_BMLIB
    if (!dev_ctx->ensure_runtime()) {
        return nullptr;
    }
#endif
    static const ggml_guid kCv84x6Guid = {
        0x43, 0x56, 0x38, 0x34, 0x58, 0x36, 0x4A, 0x49,
        0x54, 0x42, 0x41, 0x43, 0x4B, 0x45, 0x4E, 0x44
    };

    auto bctx = std::make_unique<BackendContext>(*dev_ctx);

    auto* backend = new ggml_backend{
        /* .guid    = */ const_cast<ggml_guid_t>(&kCv84x6Guid),
        /* .iface   = */ g_cv84x6_backend_i,
        /* .device  = */ dev,
        /* .context = */ bctx.release(),
    };
    return backend;
} catch (const std::exception& e) {
    std::fprintf(stderr, "[cv84x6-ggml] backend initialization failed: %s\n", e.what());
    return nullptr;
}

bool cv84x6_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft == cv84x6_dev_get_buffer_type(dev)) return true;
    if (!env_flag("CV84X6_NO_HOST_BUFT") && buft != nullptr && ggml_backend_buft_is_host(buft)) {
        return true;
    }
    return false;
}

// ============================================================================
// Static Backend Registration Singletons (API v3 / v4)
// ============================================================================

DeviceContext& g_dev_ctx() {
    static DeviceContext ctx;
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

} // namespace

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

namespace {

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
            /* .event_new            = */ cv84x6_dev_event_new,
            /* .event_free           = */ cv84x6_dev_event_free,
            /* .event_synchronize    = */ cv84x6_dev_event_synchronize,
        },
        /* .reg     = */ &g_reg_obj(),
        /* .context = */ &g_dev_ctx(),
    };
    return dev;
}

} // namespace

int cv84x6_backend_score() {
#ifdef CV84X6_ENABLE_BMLIB
    return g_dev_ctx().ensure_runtime() ? 100 : 0;
#else
    return 100;
#endif
}

} // namespace cv84x6::backend
