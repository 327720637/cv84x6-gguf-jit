#include "registry.hpp"
#include "buffer.hpp"
#include "capabilities.hpp"
#include "context.hpp"
#include "dispatch.hpp"
#include "ggml-backend-impl.h"
#ifdef CV84X6_ENABLE_BMLIB
#include "multi/execute.hpp"
#endif

#include <atomic>
#include <cstdio>
#include <memory>

namespace cv84x6::backend {

namespace {

const char* cv84x6_backend_get_name(ggml_backend_t backend) {
    if (backend && backend->context) {
        auto* bctx = static_cast<BackendContext*>(backend->context);
        if (bctx->dev_ctx) return bctx->dev_ctx->name.c_str();
    }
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
        try {
            bctx->drain_pp_async();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] synchronize drain_pp_async error: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "[cv84x6-ggml] synchronize drain_pp_async unknown error\n");
        }
        if (bctx->dev_ctx) {
            if (bctx->dev_ctx->multi_group) {
                std::string sync_err;
                if (!bctx->dev_ctx->multi_group->sync_all_noexcept(&sync_err)) {
                    std::fprintf(stderr, "[cv84x6-ggml] synchronize multi-device error: %s\n",
                                 sync_err.c_str());
                }
            } else if (bctx->dev_ctx->rt) {
                try {
                    bctx->dev_ctx->rt->sync_if_inflight();
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[cv84x6-ggml] synchronize error: %s\n", e.what());
                } catch (...) {
                    std::fprintf(stderr, "[cv84x6-ggml] synchronize unknown error\n");
                }
            }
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
        try {
            if (BareRuntime* rt = dev_ctx->ensure_runtime()) {
                rt->sync_all();
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] event synchronize error: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "[cv84x6-ggml] event synchronize unknown error\n");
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

void cv84x6_backend_get_tensor_async(ggml_backend_t backend,
                                     const ggml_tensor* tensor,
                                     void* data,
                                     size_t offset,
                                     size_t size) {
#ifdef CV84X6_ENABLE_BMLIB
    if (backend && backend->context) {
        auto* bctx = static_cast<BackendContext*>(backend->context);
        if (bctx->pp_async_state &&
            try_enqueue_multi_pp_get_tensor_async(*bctx, tensor, data, offset, size)) {
            return;
        }
        bctx->drain_pp_async();
    }
#else
    (void)backend;
#endif
    ggml_backend_tensor_get(tensor, data, offset, size);
}

const ggml_backend_i g_cv84x6_backend_i = {
    /* .get_name            = */ cv84x6_backend_get_name,
    /* .free                = */ cv84x6_backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ cv84x6_backend_get_tensor_async,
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
    if (dev && dev->context) {
        return static_cast<DeviceContext*>(dev->context)->name.c_str();
    }
    return "CV84X6";
}

const char* cv84x6_dev_get_description(ggml_backend_dev_t dev) {
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
    return dev_ctx->description();
}

void cv84x6_dev_get_memory(ggml_backend_dev_t dev, size_t* free_bytes, size_t* total_bytes) {
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
    if (dev_ctx->query_memory(*free_bytes, *total_bytes)) {
        return;
    }
    *total_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t used = dev_ctx->active_ion_bytes.load();
    *free_bytes = (*total_bytes > used) ? (*total_bytes - used) : 0ULL;
}

enum ggml_backend_dev_type cv84x6_dev_get_type(ggml_backend_dev_t dev) {
    (void)dev;
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

void cv84x6_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    auto* dev_ctx = static_cast<DeviceContext*>(dev->context);
    props->name = cv84x6_dev_get_name(dev);
    props->description = cv84x6_dev_get_description(dev);
    props->type = cv84x6_dev_get_type(dev);
    props->device_id = dev_ctx->pci_id_str.empty() ? nullptr : dev_ctx->pci_id_str.c_str();
    cv84x6_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async = false;
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = true;
#ifdef CV84X6_GGML_HAS_MMAP_SUPPORT
    props->caps.mmap_support = true;
#endif
#if GGML_BACKEND_API_VERSION == 3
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
// Multi-Device Registry State (API v3 / v4)
// ============================================================================

struct DeviceSlot {
    DeviceContext dev_ctx;
    ggml_backend_device dev_obj{};
    ggml_backend_buffer_type buft_obj{};
};

#ifdef CV84X6_ENABLE_BMLIB
std::string format_pci_bdf(int domain_bdf) {
    const unsigned int domain = static_cast<unsigned int>((domain_bdf >> 16) & 0xFFFF);
    const unsigned int bus = static_cast<unsigned int>((domain_bdf >> 8) & 0xFF);
    const unsigned int dev = static_cast<unsigned int>((domain_bdf >> 3) & 0x1F);
    const unsigned int fn = static_cast<unsigned int>(domain_bdf & 0x7);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", domain, bus, dev, fn);
    return buf;
}
#endif

const ggml_backend_device_i g_cv84x6_device_i = {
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
};

ggml_backend_buffer_type_i make_cv84x6_buft_i() noexcept {
    // Zero-initialize first so optional trailing fields across GGML API versions
    // (v2/Omni is_host_addressable, v3/v4 alloc_buffer_n) default cleanly without
    // triggering -Wmissing-field-initializers under -Wall -Wextra -Werror.
    ggml_backend_buffer_type_i iface{};
    iface.get_name = cv84x6_buft_get_name;
    iface.alloc_buffer = cv84x6_buft_alloc_buffer;
#if GGML_BACKEND_API_VERSION >= 3
    iface.alloc_buffer_n = nullptr;
#endif
    iface.get_alignment = cv84x6_buft_get_alignment;
    iface.get_max_size = cv84x6_buft_get_max_size;
    iface.get_alloc_size = cv84x6_buft_get_alloc_size;
#if GGML_BACKEND_API_VERSION >= 3
    iface.get_alloc_size_n = nullptr;
#endif
    iface.is_host = cv84x6_buft_is_host;
    return iface;
}

const ggml_backend_buffer_type_i g_cv84x6_buft_i = make_cv84x6_buft_i();

struct RegistryState {
    std::vector<std::unique_ptr<DeviceSlot>> slots;

    RegistryState() {
        std::optional<int> override_id;
        MultiChipMode multi_mode = MultiChipMode::None;
        std::optional<std::string> multi_devs_raw;
        try {
            override_id = parse_device_id_env();
            multi_mode = parse_multi_mode_env();
            if (const char* md = std::getenv("CV84X6_MULTI_DEVICES"); md && md[0] != '\0') {
                multi_devs_raw = std::string(md);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] FATAL: %s\n", e.what());
            std::fflush(stderr);
            std::exit(1);
        }

#ifdef CV84X6_ENABLE_BMLIB
        const std::vector<DeviceInfo> detected = enumerate_devices();
        std::vector<size_t> selected;
        try {
            if (multi_mode != MultiChipMode::None && !override_id.has_value()) {
                selected = select_multi_device_indices(detected, multi_devs_raw);
            } else {
                selected = select_device_indices(detected, override_id);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] FATAL: %s\n", e.what());
            std::fflush(stderr);
            std::exit(1);
        }

        if (multi_mode != MultiChipMode::None && selected.size() >= 2u) {
            auto slot = std::make_unique<DeviceSlot>();
            slot->dev_ctx.dev_id = detected[selected[0]].dev_id;
            slot->dev_ctx.mode = detected[selected[0]].mode;
            slot->dev_ctx.name = "CV84X6";
            slot->dev_ctx.is_multi_virtual = true;
            slot->dev_ctx.multi_mode = multi_mode;

            slot->dev_obj.iface = g_cv84x6_device_i;
            slot->dev_obj.reg = &g_reg_obj();
            slot->dev_obj.context = &slot->dev_ctx;

            slot->buft_obj.iface = g_cv84x6_buft_i;
            slot->buft_obj.device = &slot->dev_obj;
            slot->buft_obj.context = &slot->dev_ctx;
            slot->dev_ctx.buft = &slot->buft_obj;

            for (size_t idx : selected) {
                const DeviceInfo& info = detected[idx];
                auto sub = std::make_unique<DeviceContext>();
                sub->dev_id = info.dev_id;
                sub->mode = info.mode;
                sub->domain_bdf = info.domain_bdf;
                sub->name = "CV84X6:" + std::to_string(info.dev_id);
                sub->buft = &slot->buft_obj;
                slot->dev_ctx.multi_dev_ids.push_back(info.dev_id);
                slot->dev_ctx.multi_dev_modes.push_back(info.mode);
                slot->dev_ctx.multi_sub_devs.push_back(std::move(sub));
            }
            slots.push_back(std::move(slot));
        } else {
            const bool multi_exposed = selected.size() > 1u;
            for (size_t idx : selected) {
                const DeviceInfo& info = detected[idx];
                auto slot = std::make_unique<DeviceSlot>();
                slot->dev_ctx.dev_id = info.dev_id;
                slot->dev_ctx.mode = info.mode;
                slot->dev_ctx.domain_bdf = info.domain_bdf;
                slot->dev_ctx.name = multi_exposed
                                         ? ("CV84X6:" + std::to_string(info.dev_id))
                                         : std::string("CV84X6");
                if (info.mode == DeviceMode::PcieEp && info.domain_bdf != 0) {
                    slot->dev_ctx.pci_id_str = format_pci_bdf(info.domain_bdf);
                }
                slot->dev_obj.iface = g_cv84x6_device_i;
                slot->dev_obj.reg = &g_reg_obj();
                slot->dev_obj.context = &slot->dev_ctx;

                slot->buft_obj.iface = g_cv84x6_buft_i;
                slot->buft_obj.device = &slot->dev_obj;
                slot->buft_obj.context = &slot->dev_ctx;
                slot->dev_ctx.buft = &slot->buft_obj;

                slots.push_back(std::move(slot));
            }
        }
#else
        (void)multi_mode;
        (void)multi_devs_raw;
        try {
            (void)select_device_indices(1, override_id);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cv84x6-ggml] FATAL: %s\n", e.what());
            std::fflush(stderr);
            std::exit(1);
        }
        auto slot = std::make_unique<DeviceSlot>();
        slot->dev_ctx.dev_id = 0;
        slot->dev_ctx.mode = DeviceMode::Unknown;
        slot->dev_ctx.name = "CV84X6";
        slot->dev_obj.iface = g_cv84x6_device_i;
        slot->dev_obj.reg = &g_reg_obj();
        slot->dev_obj.context = &slot->dev_ctx;

        slot->buft_obj.iface = g_cv84x6_buft_i;
        slot->buft_obj.device = &slot->dev_obj;
        slot->buft_obj.context = &slot->dev_ctx;
        slot->dev_ctx.buft = &slot->buft_obj;
        slots.push_back(std::move(slot));
#endif
    }
};

RegistryState& g_registry_state() {
    static RegistryState state;
    return state;
}

ggml_backend_buffer_type_t cv84x6_dev_get_buffer_type(ggml_backend_dev_t dev) {
    if (dev && dev->context) {
        return static_cast<DeviceContext*>(dev->context)->buft;
    }
    return nullptr;
}

const char* cv84x6_reg_get_name(ggml_backend_reg_t reg) {
    (void)reg;
    return "CV84X6";
}

size_t cv84x6_reg_get_device_count(ggml_backend_reg_t reg) {
    (void)reg;
    return g_registry_state().slots.size();
}

ggml_backend_dev_t cv84x6_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    (void)reg;
    auto& slots = g_registry_state().slots;
    return (index < slots.size()) ? &slots[index]->dev_obj : nullptr;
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
        /* .context = */ nullptr,
    };
    return reg;
}

int cv84x6_backend_score() {
#ifdef CV84X6_ENABLE_BMLIB
    return g_registry_state().slots.empty() ? 0 : 100;
#else
    return 100;
#endif
}

} // namespace cv84x6::backend
