// ============================================================================
// Diffusion / 2D Vision Pure-Topological Graph Matcher & 1/2/4-Core NPU Executor
//
// Included by src/ggml_backend_cv84x6.cpp inside the anonymous namespace.
// Zero model/architecture name hardcoding: matches purely by GGML op types,
// tensor shapes, and producer-consumer DAG edges (covers DiT, UNet, VAE, and
// general 2D vision subgraphs across stable-diffusion.cpp and llama.cpp).
// ============================================================================

namespace sd_exec {

#ifdef CV84X6_ENABLE_BMLIB
constexpr uint8_t kTagSdAct = kTagActNeuron;     // Reusable activation/scratch ION
constexpr uint8_t kTagSdAux = 18u;               // Reusable aux constants/bias/mask ION
constexpr uint8_t kTagSdWeight = 19u;            // Repacked Conv2D / dense BF16 weight ION
constexpr size_t kMaxSdPrograms = 1024;
constexpr size_t kMaxSdWeightEntries = 2048;
constexpr uint64_t kMaxSdWeightBytes = 4ULL << 30; // 4 GiB cap (fits cleanly in 12 GiB ION)

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return ((v + a - 1u) / a) * a;
}
#endif

struct SdStats {
    uint64_t graphs_matched = 0;
    uint64_t npu_resnet_calls = 0;
    uint64_t npu_conv2d_calls = 0;
    uint64_t npu_groupnorm_calls = 0;
    uint64_t npu_upsample_calls = 0;
    uint64_t npu_adaln_calls = 0;
    uint64_t npu_gated_res_calls = 0;
    uint64_t npu_attn_calls = 0;
    uint64_t npu_linear_dq2_calls = 0;
    uint64_t npu_linear_bf16_calls = 0;
    uint64_t cpu_fallback_ops = 0;
    uint64_t plan_cache_hits = 0;
    uint64_t plan_cache_misses = 0;
    uint64_t weight_cache_hits = 0;
    uint64_t weight_cache_misses = 0;
};

struct SdRuntimeState {
    SdStats stats;
#ifdef CV84X6_ENABLE_BMLIB
    std::unordered_map<uint64_t, detail::StaticProgram> prog_cache;
    std::deque<uint64_t> prog_lru;
    IonBuffer act_ion;
    IonBuffer aux_ion;

    struct CachedWeight {
        std::shared_ptr<IonBuffer> ion;
        ggml_backend_buffer_t owner_buf = nullptr;
        uint32_t oc_pad = 0;
        uint32_t k_pad = 0;
        uint64_t bytes = 0;
    };
    std::unordered_map<uint64_t, CachedWeight> weight_cache;
    std::deque<uint64_t> weight_lru;
    uint64_t weight_cache_bytes = 0;

    void evict_weights_for_buffer(ggml_backend_buffer_t buf) {
        if (!buf || weight_cache.empty()) return;
        for (auto it = weight_cache.begin(); it != weight_cache.end(); ) {
            if (it->second.owner_buf == buf) {
                weight_cache_bytes = (weight_cache_bytes >= it->second.bytes)
                                         ? (weight_cache_bytes - it->second.bytes)
                                         : 0ULL;
                it = weight_cache.erase(it);
            } else {
                ++it;
            }
        }
        weight_lru.erase(
            std::remove_if(weight_lru.begin(), weight_lru.end(),
                           [&](uint64_t k) { return weight_cache.find(k) == weight_cache.end(); }),
            weight_lru.end());
    }

    void evict_weights_for_budget(uint64_t incoming_bytes) {
        while ((!weight_lru.empty()) &&
               (weight_cache.size() >= kMaxSdWeightEntries ||
                weight_cache_bytes + incoming_bytes > kMaxSdWeightBytes)) {
            const uint64_t victim = weight_lru.front();
            weight_lru.pop_front();
            auto vit = weight_cache.find(victim);
            if (vit != weight_cache.end()) {
                weight_cache_bytes = (weight_cache_bytes >= vit->second.bytes)
                                         ? (weight_cache_bytes - vit->second.bytes)
                                         : 0ULL;
                weight_cache.erase(vit);
            }
        }
    }

    void insert_cached_weight(uint64_t key, std::shared_ptr<IonBuffer> ion,
                              ggml_backend_buffer_t owner_buf,
                              uint32_t oc_pad, uint32_t k_pad, uint64_t bytes) {
        evict_weights_for_budget(bytes);
        weight_cache.emplace(key, CachedWeight{std::move(ion), owner_buf, oc_pad, k_pad, bytes});
        weight_lru.push_back(key);
        weight_cache_bytes += bytes;
    }

    IonBuffer& ensure_act_ion(BareRuntime& rt, size_t need_bytes, bool mmap) {
        const size_t aligned = align_up_sz(std::max<size_t>(need_bytes, 4096u), 4096u);
        if (!act_ion.valid() || act_ion.size() < aligned) {
            act_ion = rt.alloc_ion(aligned);
            if (mmap) act_ion.map();
        }
        return act_ion;
    }

    IonBuffer& ensure_aux_ion(BareRuntime& rt, size_t need_bytes, bool mmap) {
        const size_t aligned = align_up_sz(std::max<size_t>(need_bytes, 4096u), 4096u);
        if (!aux_ion.valid() || aux_ion.size() < aligned) {
            aux_ion = rt.alloc_ion(aligned);
            if (mmap) aux_ion.map();
        }
        return aux_ion;
    }

    detail::StaticProgram& get_or_build_program(BareRuntime& rt, uint64_t key, bool mmap,
                                                const std::function<void(MultiCoreCmdBuffer&)>& emit_fn) {
        auto it = prog_cache.find(key);
        if (it != prog_cache.end()) {
            stats.plan_cache_hits++;
            return it->second;
        }
        stats.plan_cache_misses++;
        if (prog_cache.size() >= kMaxSdPrograms && !prog_lru.empty()) {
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

    std::shared_ptr<IonBuffer> get_or_pack_conv_weight(BareRuntime& rt, const ggml_tensor* w,
                                                       uint32_t IC, uint32_t OC, uint32_t KH, uint32_t KW,
                                                       bool mmap, uint32_t& out_oc_pad, uint32_t& out_k_pad) {
        const uint64_t k = reinterpret_cast<uintptr_t>(w->data) ^
                           (reinterpret_cast<uintptr_t>(w->buffer) * 0x9e3779b97f4a7c15ULL) ^
                           (static_cast<uint64_t>(OC) << 32) ^
                           (static_cast<uint64_t>(IC) << 16) ^
                           (static_cast<uint64_t>(KH) << 8) ^ KW ^ 0xC02D2D01ULL;
        auto it = weight_cache.find(k);
        if (it != weight_cache.end()) {
            stats.weight_cache_hits++;
            out_oc_pad = it->second.oc_pad;
            out_k_pad = it->second.k_pad;
            return it->second.ion;
        }
        stats.weight_cache_misses++;
        const uint32_t k_raw = KH * KW * IC;
        out_k_pad = align_up_u32(k_raw, 16u);
        out_oc_pad = align_up_u32(OC, 16u);
        std::vector<uint16_t> packed(static_cast<size_t>(out_oc_pad) * out_k_pad, 0u);
        if (w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
            auto raw = fetch_tensor_bytes(w);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data() + (w->view_src ? w->view_offs : 0u));
            g_thread_pool().parallel_for(OC, 4u, [&](size_t oc_b, size_t oc_e) {
                for (size_t oc = oc_b; oc < oc_e; ++oc) {
                    uint16_t* dst_row = packed.data() + oc * out_k_pad;
                    for (uint32_t ic = 0; ic < IC; ++ic) {
                        for (uint32_t ky = 0; ky < KH; ++ky) {
                            for (uint32_t kx = 0; kx < KW; ++kx) {
                                const size_t sidx = (((oc * IC + ic) * KH + ky) * KW + kx);
                                const size_t didx = (static_cast<size_t>(ky) * KW + kx) * IC + ic;
                                dst_row[didx] = f32_to_bf16(f16_to_f32(src[sidx]));
                            }
                        }
                    }
                }
            });
        } else {
            auto w_f32 = fetch_tensor_as_f32_flat(w);
            repack_conv2d_weight_f32_to_bf16(w_f32.data(), KW, KH, IC, OC, out_k_pad, out_oc_pad, packed);
        }
        const size_t bytes = align_up_sz(packed.size() * sizeof(uint16_t), 4096u);
        auto buf = std::make_shared<IonBuffer>(rt.alloc_ion(bytes));
        if (mmap) {
            void* p = buf->map();
            if (p) {
                std::memcpy(p, packed.data(), packed.size() * sizeof(uint16_t));
                buf->flush(0, packed.size() * sizeof(uint16_t));
            } else {
                buf->upload(packed.data(), packed.size() * sizeof(uint16_t), 0);
            }
        } else {
            buf->upload(packed.data(), packed.size() * sizeof(uint16_t), 0);
        }
        insert_cached_weight(k, buf, w->buffer, out_oc_pad, out_k_pad, bytes);
        return buf;
    }

    std::shared_ptr<IonBuffer> get_or_pack_linear_bf16(BareRuntime& rt, const ggml_tensor* w,
                                                       uint32_t N, uint32_t K, bool mmap,
                                                       uint32_t& out_n_pad, uint32_t& out_k_pad) {
        const uint64_t k = reinterpret_cast<uintptr_t>(w->data) ^
                           (reinterpret_cast<uintptr_t>(w->buffer) * 0x9e3779b97f4a7c15ULL) ^
                           (static_cast<uint64_t>(N) << 32) ^
                           (static_cast<uint64_t>(K) << 8) ^
                           static_cast<uint64_t>(w->type) ^ 0xBF161234ULL;
        auto it = weight_cache.find(k);
        if (it != weight_cache.end()) {
            stats.weight_cache_hits++;
            out_n_pad = it->second.oc_pad;
            out_k_pad = it->second.k_pad;
            return it->second.ion;
        }
        stats.weight_cache_misses++;
        out_n_pad = align_up_u32(N, 16u);
        out_k_pad = align_up_u32(K, 16u);
        std::vector<uint16_t> packed(static_cast<size_t>(out_n_pad) * out_k_pad, 0u);
        if (w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
            auto raw = fetch_tensor_bytes(w);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data() + (w->view_src ? w->view_offs : 0u));
            g_thread_pool().parallel_for(N, 16u, [&](size_t n_b, size_t n_e) {
                for (size_t n = n_b; n < n_e; ++n) {
                    detail::round_half_weights(src + n * K, packed.data() + n * out_k_pad, K);
                }
            });
        } else {
            auto w_f32 = fetch_tensor_as_f32_flat(w);
            g_thread_pool().parallel_for(N, 16u, [&](size_t n_b, size_t n_e) {
                for (size_t n = n_b; n < n_e; ++n) {
                    f32_to_bf16_vec(w_f32.data() + n * K, packed.data() + n * out_k_pad, K);
                }
            });
        }
        const size_t bytes = align_up_sz(packed.size() * sizeof(uint16_t), 4096u);
        auto buf = std::make_shared<IonBuffer>(rt.alloc_ion(bytes));
        if (mmap) {
            void* p = buf->map();
            if (p) {
                std::memcpy(p, packed.data(), packed.size() * sizeof(uint16_t));
                buf->flush(0, packed.size() * sizeof(uint16_t));
            } else {
                buf->upload(packed.data(), packed.size() * sizeof(uint16_t), 0);
            }
        } else {
            buf->upload(packed.data(), packed.size() * sizeof(uint16_t), 0);
        }
        insert_cached_weight(k, buf, w->buffer, out_n_pad, out_k_pad, bytes);
        return buf;
    }
#endif
};

inline std::mutex& state_mutex() {
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<const Cv84x6BackendContext*, std::unique_ptr<SdRuntimeState>>& state_map() {
    static std::unordered_map<const Cv84x6BackendContext*, std::unique_ptr<SdRuntimeState>> m;
    return m;
}

inline SdRuntimeState& get_state(const Cv84x6BackendContext* ctx) {
    std::lock_guard<std::mutex> lk(state_mutex());
    auto& ptr = state_map()[ctx];
    if (!ptr) ptr = std::make_unique<SdRuntimeState>();
    return *ptr;
}

inline void on_buffer_freed(ggml_backend_buffer_t buf) {
#ifdef CV84X6_ENABLE_BMLIB
    if (!buf) return;
    std::lock_guard<std::mutex> lk(state_mutex());
    for (auto& kv : state_map()) {
        if (kv.second) kv.second->evict_weights_for_buffer(buf);
    }
#else
    (void)buf;
#endif
}

inline void release_state(const Cv84x6BackendContext* ctx, bool print_stats) {
    std::unique_ptr<SdRuntimeState> doomed;
    {
        std::lock_guard<std::mutex> lk(state_mutex());
        auto it = state_map().find(ctx);
        if (it != state_map().end()) {
            doomed = std::move(it->second);
            state_map().erase(it);
        }
    }
    if (doomed && print_stats && doomed->stats.graphs_matched > 0) {
        const auto& s = doomed->stats;
        std::fprintf(stderr,
                     "[cv84x6-sd] graphs=%llu resnet=%llu conv2d=%llu gn=%llu up=%llu "
                     "adaln=%llu gres=%llu attn=%llu lin_dq2=%llu lin_bf16=%llu "
                     "cpu_fb=%llu plan_hit=%llu plan_miss=%llu w_hit=%llu w_miss=%llu\n",
                     static_cast<unsigned long long>(s.graphs_matched),
                     static_cast<unsigned long long>(s.npu_resnet_calls),
                     static_cast<unsigned long long>(s.npu_conv2d_calls),
                     static_cast<unsigned long long>(s.npu_groupnorm_calls),
                     static_cast<unsigned long long>(s.npu_upsample_calls),
                     static_cast<unsigned long long>(s.npu_adaln_calls),
                     static_cast<unsigned long long>(s.npu_gated_res_calls),
                     static_cast<unsigned long long>(s.npu_attn_calls),
                     static_cast<unsigned long long>(s.npu_linear_dq2_calls),
                     static_cast<unsigned long long>(s.npu_linear_bf16_calls),
                     static_cast<unsigned long long>(s.cpu_fallback_ops),
                     static_cast<unsigned long long>(s.plan_cache_hits),
                     static_cast<unsigned long long>(s.plan_cache_misses),
                     static_cast<unsigned long long>(s.weight_cache_hits),
                     static_cast<unsigned long long>(s.weight_cache_misses));
    }
}

#ifdef CV84X6_ENABLE_BMLIB
inline uint64_t hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}
#endif

inline const ggml_tensor* peel_reshape_view(const ggml_tensor* t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

// ============================================================================
// Exact CPU Single-Op Fallback for SD/2D Ops
// ============================================================================

inline bool try_execute_sd_single_op_fallback(const ggml_tensor* node, enum ggml_status& out_status) {
    if (!node) return false;
    switch (node->op) {
        case GGML_OP_GROUP_NORM: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            const uint32_t W = static_cast<uint32_t>(node->ne[0]);
            const uint32_t H = static_cast<uint32_t>(node->ne[1]);
            const uint32_t C = static_cast<uint32_t>(node->ne[2]);
            const uint32_t N = static_cast<uint32_t>(node->ne[3]);
            const uint32_t G = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(node, 0)));
            float eps = op_param_f32(node, 1);
            if (eps <= 0.0f) eps = 1e-6f;
            auto y = cpu_ref_groupnorm_2d(x, nullptr, nullptr, N, C, H, W, G, eps, DiffusionActKind::None);
            store_f32_to_tensor(node, y);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_CONV_2D: {
            auto w = fetch_tensor_as_f32_flat(node->src[0]);
            auto x = fetch_tensor_as_f32_flat(node->src[1]);
            const uint32_t KW = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t KH = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t IC = static_cast<uint32_t>(node->src[0]->ne[2]);
            const uint32_t OC = static_cast<uint32_t>(node->src[0]->ne[3]);
            const uint32_t IW = static_cast<uint32_t>(node->src[1]->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t N = static_cast<uint32_t>(node->src[1]->ne[3]);
            const uint32_t sw = static_cast<uint32_t>(op_param_i32(node, 0));
            const uint32_t sh = static_cast<uint32_t>(op_param_i32(node, 1));
            const uint32_t pw = static_cast<uint32_t>(op_param_i32(node, 2));
            const uint32_t ph = static_cast<uint32_t>(op_param_i32(node, 3));
            const uint32_t dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(node, 4)));
            const uint32_t dh = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(node, 5)));
            auto y = cpu_ref_conv2d_nchw(x, w, nullptr, N, IC, IH, IW, OC, KH, KW,
                                         sh, sw, ph, ph, pw, pw, dh, dw, nullptr, DiffusionActKind::None);
            store_f32_to_tensor(node, y);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_UPSCALE: {
            const int32_t mode = op_param_i32(node, 0) & 0xFF;
            if (mode != static_cast<int32_t>(GGML_SCALE_MODE_NEAREST)) {
                return false; // Bilinear is handled by execute_single_op_fallback
            }
            auto src = fetch_tensor_as_f32_flat(node->src[0]);
            const uint32_t IW = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t C = static_cast<uint32_t>(node->ne[2]);
            const uint32_t N = static_cast<uint32_t>(node->ne[3]);
            const uint32_t OW = static_cast<uint32_t>(node->ne[0]);
            const uint32_t OH = static_cast<uint32_t>(node->ne[1]);
            auto y = cpu_ref_upsample_2d_nchw(src, N, C, IH, IW, OH, OW, UpsampleMode2d::Nearest, false);
            store_f32_to_tensor(node, y);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_TIMESTEP_EMBEDDING: {
            auto ts = fetch_tensor_as_f32_flat(node->src[0]);
            const int32_t dim = op_param_i32(node, 0);
            const int32_t max_period = op_param_i32(node, 1);
            const int32_t half = dim / 2;
            const size_t n_ts = static_cast<size_t>(node->src[0]->ne[0]);
            std::vector<float> out(n_ts * static_cast<size_t>(dim), 0.0f);
            const float neg_log_mp = -std::log(static_cast<float>(max_period));
            for (size_t i = 0; i < n_ts; ++i) {
                const float tval = ts[i];
                float* dst = out.data() + i * static_cast<size_t>(dim);
                for (int32_t j = 0; j < half; ++j) {
                    const float freq = std::exp(neg_log_mp * static_cast<float>(j) / static_cast<float>(half));
                    const float arg = tval * freq;
                    dst[j] = std::cos(arg);
                    dst[j + half] = std::sin(arg);
                }
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_ARANGE: {
            const float start = op_param_f32(node, 0);
            const float step = op_param_f32(node, 2);
            const size_t n = static_cast<size_t>(ggml_nelements(node));
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) {
                out[i] = start + static_cast<float>(i) * step;
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_UNARY: {
            if (ggml_get_unary_op(node) != GGML_UNARY_OP_GELU_QUICK) return false;
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                out[i] = x[i] / (1.0f + std::exp(-1.702f * x[i]));
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_CONCAT: {
            const int32_t dim = op_param_i32(node, 0);
            if (dim != 2 && dim != 3) return false;
            auto a = fetch_tensor_as_f32_flat(node->src[0]);
            auto b = fetch_tensor_as_f32_flat(node->src[1]);
            const int64_t a0 = node->src[0]->ne[0], a1 = node->src[0]->ne[1],
                          a2 = node->src[0]->ne[2], a3 = node->src[0]->ne[3];
            const int64_t b0 = node->src[1]->ne[0], b1 = node->src[1]->ne[1],
                          b2 = node->src[1]->ne[2];
            const int64_t d0 = node->ne[0], d1 = node->ne[1], d2 = node->ne[2], d3 = node->ne[3];
            std::vector<float> out(static_cast<size_t>(d0 * d1 * d2 * d3), 0.0f);
            for (int64_t i3 = 0; i3 < d3; ++i3) {
                for (int64_t i2 = 0; i2 < d2; ++i2) {
                    for (int64_t i1 = 0; i1 < d1; ++i1) {
                        for (int64_t i0 = 0; i0 < d0; ++i0) {
                            const size_t oi = static_cast<size_t>(((i3 * d2 + i2) * d1 + i1) * d0 + i0);
                            if (dim == 2) {
                                if (i2 < a2) {
                                    out[oi] = a[static_cast<size_t>(((i3 * a2 + i2) * a1 + i1) * a0 + i0)];
                                } else {
                                    out[oi] = b[static_cast<size_t>(((i3 * b2 + (i2 - a2)) * b1 + i1) * b0 + i0)];
                                }
                            } else {
                                if (i3 < a3) {
                                    out[oi] = a[static_cast<size_t>(((i3 * a2 + i2) * a1 + i1) * a0 + i0)];
                                } else {
                                    out[oi] = b[static_cast<size_t>((((i3 - a3) * b2 + i2) * b1 + i1) * b0 + i0)];
                                }
                            }
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_REPEAT: {
            const ggml_tensor* s = node->src[0];
            if (!s) return false;
            const int64_t s0 = s->ne[0], s1 = s->ne[1], s2 = s->ne[2], s3 = s->ne[3];
            const int64_t d0 = node->ne[0], d1 = node->ne[1], d2 = node->ne[2], d3 = node->ne[3];
            if (s0 <= 0 || s1 <= 0 || s2 <= 0 || s3 <= 0) return false;
            const size_t total = static_cast<size_t>(d0 * d1 * d2 * d3);
            if (node->type == GGML_TYPE_I32 && s->type == GGML_TYPE_I32) {
                auto raw = fetch_tensor_bytes(s);
                const uint8_t* ptr = raw.data() + (s->view_src ? s->view_offs : 0u);
                std::vector<int32_t> out(total, 0);
                size_t idx = 0;
                for (int64_t i3 = 0; i3 < d3; ++i3) {
                    const int64_t a3 = i3 % s3;
                    for (int64_t i2 = 0; i2 < d2; ++i2) {
                        const int64_t a2 = i2 % s2;
                        for (int64_t i1 = 0; i1 < d1; ++i1) {
                            const int64_t a1 = i1 % s1;
                            for (int64_t i0 = 0; i0 < d0; ++i0) {
                                const int64_t a0 = i0 % s0;
                                int32_t v = 0;
                                std::memcpy(&v, ptr + a3 * s->nb[3] + a2 * s->nb[2] + a1 * s->nb[1] + a0 * s->nb[0],
                                            sizeof(int32_t));
                                out[idx++] = v;
                            }
                        }
                    }
                }
                write_tensor_from_host(node, out.data(), total * sizeof(int32_t));
                out_status = GGML_STATUS_SUCCESS;
                return true;
            }
            auto src = fetch_tensor_as_f32_flat(s);
            std::vector<float> out(total, 0.0f);
            if (s0 == 1 && s1 == d1 && s2 == d2 && s3 == d3) {
                const size_t rows = static_cast<size_t>(d1 * d2 * d3);
                for (size_t r = 0; r < rows; ++r) {
                    const float v = src[r];
                    float* dst_r = out.data() + r * static_cast<size_t>(d0);
                    for (int64_t i0 = 0; i0 < d0; ++i0) dst_r[i0] = v;
                }
            } else {
                size_t idx = 0;
                for (int64_t i3 = 0; i3 < d3; ++i3) {
                    const int64_t a3 = i3 % s3;
                    for (int64_t i2 = 0; i2 < d2; ++i2) {
                        const int64_t a2 = i2 % s2;
                        for (int64_t i1 = 0; i1 < d1; ++i1) {
                            const int64_t a1 = i1 % s1;
                            const size_t base = static_cast<size_t>(((a3 * s2 + a2) * s1 + a1) * s0);
                            for (int64_t i0 = 0; i0 < d0; ++i0) {
                                out[idx++] = src[base + static_cast<size_t>(i0 % s0)];
                            }
                        }
                    }
                }
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

        case GGML_OP_SQRT: {
            auto x = fetch_tensor_as_f32_flat(node->src[0]);
            std::vector<float> out(x.size());
            for (size_t i = 0; i < x.size(); ++i) out[i] = std::sqrt(x[i]);
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }

#ifdef CV84X6_ENABLE_BMLIB
        case GGML_OP_GET_ROWS: {
            // Fast row-only DQ2 lookup for device-resident quantized embedding tables (e.g. Qwen3 TE embed_tokens)
            // so we never download/dequantize 150K+ vocabulary rows on CPU!
            const ggml_tensor* src_t = node->src[0];
            if (!src_t || !node->src[1] || node->src[1]->type != GGML_TYPE_I32 ||
                node->type != GGML_TYPE_F32 || node->ne[2] != 1 || node->ne[3] != 1 ||
                src_t->ne[2] != 1 || src_t->ne[3] != 1 || !is_repackable_weight(src_t) ||
                !src_t->buffer || ggml_backend_buffer_is_host(src_t->buffer)) {
                return false;
            }
            auto* bctx = g_buf_reg().find(src_t->buffer);
            if (!bctx || !bctx->ion.valid()) return false;
            RepackedTensorInfo rmeta;
            {
                std::lock_guard<std::mutex> lk(bctx->mu);
                auto it = bctx->repacked_map.find(bctx->offset_of(src_t));
                if (it == bctx->repacked_map.end() || it->second.moe_sliced.enabled() || it->second.E != 1u) {
                    return false;
                }
                rmeta = it->second;
            }
            const size_t n_idx = static_cast<size_t>(ggml_nelements(node->src[1]));
            std::vector<int32_t> idxs(n_idx, 0);
            if (!read_tensor_to_host(node->src[1], idxs.data(), n_idx * sizeof(int32_t))) return false;
            const uint32_t K = rmeta.K;
            const uint32_t row_p0 = (rmeta.weight_bits == 8u) ? K : (K / 2u);
            const uint32_t row_p1 = (rmeta.weight_bits == 5u) ? (K / 8u)
                                                               : ((rmeta.weight_bits == 6u) ? (K / 4u) : 0u);
            const uint64_t p1_base = rmeta.w_offset + static_cast<uint64_t>(rmeta.N) * row_p0;
            const uint32_t q_cnt = K / rmeta.group_size;
            Dq2PackedWeight row_hp;
            row_hp.N = 1u;
            row_hp.K = K;
            row_hp.group_size = rmeta.group_size;
            row_hp.weight_bits = rmeta.weight_bits;
            row_hp.weight_signed = false;
            row_hp.sym_zp_bf16 = rmeta.sym_zp_bf16;
            row_hp.weights.resize(static_cast<size_t>(row_p0) + row_p1);
            const bool sym_2b = row_hp.has_sym_scale_2b();
            if (sym_2b) row_hp.scale_bf16.resize(q_cnt);
            else row_hp.scale_zp.resize(q_cnt);
            const uint64_t q_row_bytes = static_cast<uint64_t>(q_cnt) * (sym_2b ? sizeof(uint16_t) : sizeof(uint32_t));
            std::vector<float> out(n_idx * static_cast<size_t>(K), 0.0f);
            for (size_t r = 0; r < n_idx; ++r) {
                const int32_t ri = idxs[r];
                if (ri < 0 || static_cast<uint32_t>(ri) >= rmeta.N) continue;
                bctx->ion.download(row_hp.weights.data(), row_p0,
                                   static_cast<size_t>(rmeta.w_offset + static_cast<uint64_t>(ri) * row_p0));
                if (row_p1 > 0u) {
                    bctx->ion.download(row_hp.weights.data() + row_p0, row_p1,
                                       static_cast<size_t>(p1_base + static_cast<uint64_t>(ri) * row_p1));
                }
                if (sym_2b) {
                    bctx->ion.download(row_hp.scale_bf16.data(), q_row_bytes,
                                       static_cast<size_t>(rmeta.q_offset + static_cast<uint64_t>(ri) * q_row_bytes));
                } else {
                    bctx->ion.download(row_hp.scale_zp.data(), q_row_bytes,
                                       static_cast<size_t>(rmeta.q_offset + static_cast<uint64_t>(ri) * q_row_bytes));
                }
                auto dq = simulate_dq2_to_f32(row_hp);
                std::memcpy(out.data() + r * static_cast<size_t>(K), dq.data(), static_cast<size_t>(K) * sizeof(float));
            }
            store_f32_to_tensor(node, out);
            out_status = GGML_STATUS_SUCCESS;
            return true;
        }
#endif

        default:
            return false;
    }
}

// ============================================================================
// Pure Topological Diffusion / 2D Vision Segment Descriptions
// ============================================================================

struct SdGraphSegment {
    enum class Kind {
        FusedConv2D,
        FusedGroupNorm2D,
        FusedResNet2D,
        Upsample2D,
        AdaLNZero,
        GatedResidual,
        JointAttention,
        Linear2D,
    };

    Kind kind = Kind::Linear2D;
    int last_node_idx = -1;
    std::vector<int> owned_nodes;

    const ggml_tensor* input = nullptr;
    const ggml_tensor* output = nullptr;
    const ggml_tensor* weight = nullptr;
    const ggml_tensor* bias = nullptr;
    DiffusionActKind act = DiffusionActKind::None;

    uint32_t sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;

    uint32_t num_groups = 32;
    float eps = 1e-6f;
    const ggml_tensor* gn_gamma = nullptr;
    const ggml_tensor* gn_beta = nullptr;

    UpsampleMode2d up_mode = UpsampleMode2d::Nearest;
    bool up_align_corners = false;

    bool adaln_rms = false;
    const ggml_tensor* adaln_norm_w = nullptr;
    const ggml_tensor* adaln_norm_b = nullptr;
    const ggml_tensor* adaln_scale = nullptr;
    const ggml_tensor* adaln_shift = nullptr;

    const ggml_tensor* gres_residual = nullptr;
    const ggml_tensor* gres_gate = nullptr;
    bool gres_tanh = false;

    const ggml_tensor* attn_q = nullptr;
    const ggml_tensor* attn_k = nullptr;
    const ggml_tensor* attn_v = nullptr;
    const ggml_tensor* attn_mask = nullptr;
    float attn_scale = 0.0f;

    const ggml_tensor* rn_gn1_w = nullptr;
    const ggml_tensor* rn_gn1_b = nullptr;
    uint32_t rn_gn1_groups = 32;
    float rn_gn1_eps = 1e-6f;
    const ggml_tensor* rn_c1_w = nullptr;
    const ggml_tensor* rn_c1_b = nullptr;
    const ggml_tensor* rn_temb = nullptr;
    const ggml_tensor* rn_gn2_w = nullptr;
    const ggml_tensor* rn_gn2_b = nullptr;
    uint32_t rn_gn2_groups = 32;
    float rn_gn2_eps = 1e-6f;
    const ggml_tensor* rn_c2_w = nullptr;
    const ggml_tensor* rn_c2_b = nullptr;
    const ggml_tensor* rn_sc_w = nullptr;
    const ggml_tensor* rn_sc_b = nullptr;
};

inline bool is_1d_channel_broadcast(const ggml_tensor* t, int64_t C) {
    if (!t) return false;
    const ggml_tensor* base = peel_reshape_view(t);
    if (!base) return false;
    if (ggml_nelements(t) != C) return false;
    return (t->ne[0] == 1 && t->ne[1] == 1 && t->ne[2] == C && t->ne[3] == 1) ||
           (t->ne[0] == C && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1);
}

inline bool plan_diffusion_2d_segments(ggml_cgraph* cgraph, std::vector<SdGraphSegment>& out) {
    out.clear();
    if (!cgraph) return false;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (n_nodes <= 0) return false;

    std::unordered_map<const ggml_tensor*, int> idx_of;
    std::unordered_map<const ggml_tensor*, int> uses;
    idx_of.reserve(static_cast<size_t>(n_nodes) * 2u);
    uses.reserve(static_cast<size_t>(n_nodes) * 2u);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        idx_of[n] = i;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s]) uses[n->src[s]]++;
        }
    }
    uses[ggml_graph_node(cgraph, n_nodes - 1)]++;

    bool has_sd_op = false;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor* n = ggml_graph_node(cgraph, i);
        if (n->op == GGML_OP_GROUP_NORM || n->op == GGML_OP_CONV_2D || n->op == GGML_OP_IM2COL ||
            n->op == GGML_OP_UPSCALE || n->op == GGML_OP_TIMESTEP_EMBEDDING ||
            n->op == GGML_OP_FLASH_ATTN_EXT ||
            ((n->op == GGML_OP_NORM || n->op == GGML_OP_RMS_NORM) && ggml_nrows(n) >= 4)) {
            has_sd_op = true;
            break;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1] &&
            n->src[0]->buffer && n->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            has_sd_op = true;
            break;
        }
    }
    if (!has_sd_op) return false;

    std::vector<uint8_t> claimed(static_cast<size_t>(n_nodes), 0u);

    auto find_single_consumer = [&](const ggml_tensor* t, int start_idx) -> int {
        auto uit = uses.find(t);
        if (uit == uses.end() || uit->second != 1) return -1;
        for (int j = start_idx + 1; j < n_nodes; ++j) {
            if (claimed[static_cast<size_t>(j)]) continue;
            const ggml_tensor* cand = ggml_graph_node(cgraph, j);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cand->src[s] == t) return j;
            }
        }
        return -1;
    };

    auto try_attach_unary_act = [&](const ggml_tensor*& cur, int& cur_idx,
                                    std::vector<int>& owned, DiffusionActKind& act) {
        int next_idx = find_single_consumer(cur, cur_idx);
        if (next_idx < 0) return;
        const ggml_tensor* nxt = ggml_graph_node(cgraph, next_idx);
        if (nxt->op == GGML_OP_UNARY && nxt->src[0] == cur && nxt->type == GGML_TYPE_F32) {
            auto uop = ggml_get_unary_op(nxt);
            if (uop == GGML_UNARY_OP_SILU) {
                act = DiffusionActKind::Silu;
                cur = nxt;
                cur_idx = next_idx;
                owned.push_back(next_idx);
            } else if (uop == GGML_UNARY_OP_GELU) {
                act = DiffusionActKind::GeluTanh;
                cur = nxt;
                cur_idx = next_idx;
                owned.push_back(next_idx);
            }
        }
    };

    std::vector<SdGraphSegment> raw_segs;

    for (int i = 0; i < n_nodes; ++i) {
        if (claimed[static_cast<size_t>(i)]) continue;
        const ggml_tensor* n = ggml_graph_node(cgraph, i);

        // 1a. FusedConv2D: ggml_conv_2d (IM2COL -> RESHAPE -> MUL_MAT -> RESHAPE -> PERMUTE -> CONT [+ bias] [+ act])
        if (n->op == GGML_OP_IM2COL && n->src[0] && n->src[1] && n->src[1]->type == GGML_TYPE_F32) {
            const ggml_tensor* w = n->src[0];
            const ggml_tensor* x = n->src[1];
            if (op_param_i32(n, 6) != 0 && w->ne[2] == x->ne[2] && x->ne[3] >= 1) {
                int r_i2c_idx = find_single_consumer(n, i);
                if (r_i2c_idx >= 0 && ggml_graph_node(cgraph, r_i2c_idx)->op == GGML_OP_RESHAPE) {
                    const ggml_tensor* r_i2c = ggml_graph_node(cgraph, r_i2c_idx);
                    int mm_idx = find_single_consumer(r_i2c, r_i2c_idx);
                    if (mm_idx >= 0) {
                        const ggml_tensor* mm = ggml_graph_node(cgraph, mm_idx);
                        if (mm->op == GGML_OP_MUL_MAT && mm->src[0] == r_i2c &&
                            peel_reshape_view(mm->src[1]) == w) {
                            int r4_idx = find_single_consumer(mm, mm_idx);
                            if (r4_idx >= 0 && ggml_graph_node(cgraph, r4_idx)->op == GGML_OP_RESHAPE) {
                                int perm_idx = find_single_consumer(ggml_graph_node(cgraph, r4_idx), r4_idx);
                                if (perm_idx >= 0 && ggml_graph_node(cgraph, perm_idx)->op == GGML_OP_PERMUTE) {
                                    int cont_idx = find_single_consumer(ggml_graph_node(cgraph, perm_idx), perm_idx);
                                    if (cont_idx >= 0 && ggml_graph_node(cgraph, cont_idx)->op == GGML_OP_CONT) {
                                        std::vector<int> owned = {i, r_i2c_idx};
                                        auto wit = idx_of.find(mm->src[1]);
                                        if (wit != idx_of.end() && mm->src[1]->op == GGML_OP_RESHAPE &&
                                            uses[mm->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
                                            owned.push_back(wit->second);
                                        }
                                        owned.push_back(mm_idx);
                                        owned.push_back(r4_idx);
                                        owned.push_back(perm_idx);
                                        owned.push_back(cont_idx);
                                        const ggml_tensor* cur = ggml_graph_node(cgraph, cont_idx);
                                        int cur_idx = cont_idx;
                                        const ggml_tensor* bias = nullptr;
                                        int badd_idx = find_single_consumer(cur, cur_idx);
                                        if (badd_idx >= 0) {
                                            const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                                            if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
                                                is_1d_channel_broadcast(badd->src[1], w->ne[3])) {
                                                bias = peel_reshape_view(badd->src[1]);
                                                auto bit = idx_of.find(badd->src[1]);
                                                if (bit != idx_of.end() && badd->src[1]->op == GGML_OP_RESHAPE &&
                                                    uses[badd->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                                                    owned.push_back(bit->second);
                                                }
                                                owned.push_back(badd_idx);
                                                cur = badd;
                                                cur_idx = badd_idx;
                                            }
                                        }
                                        DiffusionActKind act = DiffusionActKind::None;
                                        try_attach_unary_act(cur, cur_idx, owned, act);

                                        SdGraphSegment seg;
                                        seg.kind = SdGraphSegment::Kind::FusedConv2D;
                                        seg.input = x;
                                        seg.output = cur;
                                        seg.weight = w;
                                        seg.bias = bias;
                                        seg.act = act;
                                        seg.sw = static_cast<uint32_t>(op_param_i32(n, 0));
                                        seg.sh = static_cast<uint32_t>(op_param_i32(n, 1));
                                        seg.pw = static_cast<uint32_t>(op_param_i32(n, 2));
                                        seg.ph = static_cast<uint32_t>(op_param_i32(n, 3));
                                        seg.dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 4)));
                                        seg.dh = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 5)));
                                        std::sort(owned.begin(), owned.end());
                                        seg.owned_nodes = std::move(owned);
                                        seg.last_node_idx = seg.owned_nodes.back();
                                        for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
                                        raw_segs.push_back(std::move(seg));
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 1b. FusedConv2D: direct GGML_OP_CONV_2D [+ bias] [+ act]
        if (n->op == GGML_OP_CONV_2D && n->src[0] && n->src[1] && n->src[1]->type == GGML_TYPE_F32) {
            std::vector<int> owned = {i};
            const ggml_tensor* cur = n;
            int cur_idx = i;
            const ggml_tensor* bias = nullptr;
            int badd_idx = find_single_consumer(cur, cur_idx);
            if (badd_idx >= 0) {
                const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
                    is_1d_channel_broadcast(badd->src[1], n->src[0]->ne[3])) {
                    bias = peel_reshape_view(badd->src[1]);
                    auto bit = idx_of.find(badd->src[1]);
                    if (bit != idx_of.end() && badd->src[1]->op == GGML_OP_RESHAPE &&
                        uses[badd->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                        owned.push_back(bit->second);
                    }
                    owned.push_back(badd_idx);
                    cur = badd;
                    cur_idx = badd_idx;
                }
            }
            DiffusionActKind act = DiffusionActKind::None;
            try_attach_unary_act(cur, cur_idx, owned, act);

            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::FusedConv2D;
            seg.input = n->src[1];
            seg.output = cur;
            seg.weight = n->src[0];
            seg.bias = bias;
            seg.act = act;
            seg.sw = static_cast<uint32_t>(op_param_i32(n, 0));
            seg.sh = static_cast<uint32_t>(op_param_i32(n, 1));
            seg.pw = static_cast<uint32_t>(op_param_i32(n, 2));
            seg.ph = static_cast<uint32_t>(op_param_i32(n, 3));
            seg.dw = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 4)));
            seg.dh = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 5)));
            std::sort(owned.begin(), owned.end());
            seg.owned_nodes = std::move(owned);
            seg.last_node_idx = seg.owned_nodes.back();
            for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
            raw_segs.push_back(std::move(seg));
            continue;
        }

        // 2. FusedGroupNorm2D: GROUP_NORM [+ MUL(w)] [+ ADD(b)] [+ SILU/GELU]
        if (n->op == GGML_OP_GROUP_NORM && n->src[0] && n->type == GGML_TYPE_F32 &&
            n->ne[2] >= 16 && (n->ne[2] % 16) == 0) {
            std::vector<int> owned = {i};
            const ggml_tensor* cur = n;
            int cur_idx = i;
            const ggml_tensor* gn_w = nullptr;
            const ggml_tensor* gn_b = nullptr;
            const int64_t C = n->ne[2];

            int m_idx = find_single_consumer(cur, cur_idx);
            if (m_idx >= 0) {
                const ggml_tensor* mn = ggml_graph_node(cgraph, m_idx);
                if (mn->op == GGML_OP_MUL && mn->src[0] == cur && is_1d_channel_broadcast(mn->src[1], C)) {
                    gn_w = peel_reshape_view(mn->src[1]);
                    auto wit = idx_of.find(mn->src[1]);
                    if (wit != idx_of.end() && mn->src[1]->op == GGML_OP_RESHAPE &&
                        uses[mn->src[1]] == 1 && !claimed[static_cast<size_t>(wit->second)]) {
                        owned.push_back(wit->second);
                    }
                    owned.push_back(m_idx);
                    cur = mn;
                    cur_idx = m_idx;
                }
            }
            int a_idx = find_single_consumer(cur, cur_idx);
            if (a_idx >= 0) {
                const ggml_tensor* an = ggml_graph_node(cgraph, a_idx);
                if (an->op == GGML_OP_ADD && an->src[0] == cur && is_1d_channel_broadcast(an->src[1], C)) {
                    gn_b = peel_reshape_view(an->src[1]);
                    auto bit = idx_of.find(an->src[1]);
                    if (bit != idx_of.end() && an->src[1]->op == GGML_OP_RESHAPE &&
                        uses[an->src[1]] == 1 && !claimed[static_cast<size_t>(bit->second)]) {
                        owned.push_back(bit->second);
                    }
                    owned.push_back(a_idx);
                    cur = an;
                    cur_idx = a_idx;
                }
            }
            DiffusionActKind act = DiffusionActKind::None;
            try_attach_unary_act(cur, cur_idx, owned, act);

            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::FusedGroupNorm2D;
            seg.input = n->src[0];
            seg.output = cur;
            seg.num_groups = static_cast<uint32_t>(std::max<int32_t>(1, op_param_i32(n, 0)));
            seg.eps = op_param_f32(n, 1);
            if (seg.eps <= 0.0f) seg.eps = 1e-6f;
            seg.gn_gamma = gn_w;
            seg.gn_beta = gn_b;
            seg.act = act;
            std::sort(owned.begin(), owned.end());
            seg.owned_nodes = std::move(owned);
            seg.last_node_idx = seg.owned_nodes.back();
            for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
            raw_segs.push_back(std::move(seg));
            continue;
        }

        // 3. Upsample2D: GGML_OP_UPSCALE (Nearest or Bilinear)
        if (n->op == GGML_OP_UPSCALE && n->src[0] && n->type == GGML_TYPE_F32 &&
            n->ne[2] >= 16 && (n->ne[0] * n->ne[1]) >= 16) {
            const int32_t raw_mode = op_param_i32(n, 0);
            const int32_t m = raw_mode & 0xFF;
            if (m == static_cast<int32_t>(GGML_SCALE_MODE_NEAREST) ||
                m == static_cast<int32_t>(GGML_SCALE_MODE_BILINEAR)) {
                SdGraphSegment seg;
                seg.kind = SdGraphSegment::Kind::Upsample2D;
                seg.input = n->src[0];
                seg.output = n;
                seg.up_mode = (m == static_cast<int32_t>(GGML_SCALE_MODE_NEAREST))
                                  ? UpsampleMode2d::Nearest
                                  : UpsampleMode2d::Bilinear;
                seg.up_align_corners = (raw_mode & static_cast<int32_t>(GGML_SCALE_FLAG_ALIGN_CORNERS)) != 0;
                seg.owned_nodes = {i};
                seg.last_node_idx = i;
                claimed[static_cast<size_t>(i)] = 1u;
                raw_segs.push_back(std::move(seg));
                continue;
            }
        }

        // 4. AdaLNZero: (NORM/RMS_NORM) [+ affine] -> MUL(scale) -> ADD(norm) [+ ADD(shift)]
        if ((n->op == GGML_OP_NORM || n->op == GGML_OP_RMS_NORM) && n->src[0] &&
            n->type == GGML_TYPE_F32 && (n->ne[0] % 16) == 0 && ggml_nrows(n) >= 4) {
            std::vector<int> owned = {i};
            const ggml_tensor* cur = n;
            int cur_idx = i;
            const ggml_tensor* nw = nullptr;
            const ggml_tensor* nb = nullptr;

            int next_idx = find_single_consumer(cur, cur_idx);
            if (next_idx >= 0) {
                const ggml_tensor* cand = ggml_graph_node(cgraph, next_idx);
                if (cand->op == GGML_OP_MUL && cand->src[0] == cur &&
                    cand->src[1] && cand->src[1]->ne[0] == n->ne[0] && ggml_nrows(cand->src[1]) == 1 &&
                    cand->src[1]->op == GGML_OP_NONE) {
                    nw = cand->src[1];
                    owned.push_back(next_idx);
                    cur = cand;
                    cur_idx = next_idx;
                    int nb_idx = find_single_consumer(cur, cur_idx);
                    if (nb_idx >= 0) {
                        const ggml_tensor* nbn = ggml_graph_node(cgraph, nb_idx);
                        if (nbn->op == GGML_OP_ADD && nbn->src[0] == cur &&
                            nbn->src[1] && nbn->src[1]->ne[0] == n->ne[0] && ggml_nrows(nbn->src[1]) == 1 &&
                            nbn->src[1]->op == GGML_OP_NONE) {
                            nb = nbn->src[1];
                            owned.push_back(nb_idx);
                            cur = nbn;
                            cur_idx = nb_idx;
                        }
                    }
                }
            }
            auto uit = uses.find(cur);
            if (uit != uses.end() && uit->second == 2) {
                int mul_idx = -1, add_idx = -1;
                for (int j = cur_idx + 1; j < n_nodes; ++j) {
                    if (claimed[static_cast<size_t>(j)]) continue;
                    const ggml_tensor* c = ggml_graph_node(cgraph, j);
                    if (c->op == GGML_OP_MUL && (c->src[0] == cur || c->src[1] == cur)) {
                        mul_idx = j;
                    } else if (c->op == GGML_OP_ADD && mul_idx >= 0 &&
                               ((c->src[0] == cur && c->src[1] == ggml_graph_node(cgraph, mul_idx)) ||
                                (c->src[1] == cur && c->src[0] == ggml_graph_node(cgraph, mul_idx)))) {
                        add_idx = j;
                        break;
                    }
                }
                if (mul_idx >= 0 && add_idx >= 0 && uses[ggml_graph_node(cgraph, mul_idx)] == 1) {
                    const ggml_tensor* mn = ggml_graph_node(cgraph, mul_idx);
                    const ggml_tensor* scale_t = (mn->src[0] == cur) ? mn->src[1] : mn->src[0];
                    if (scale_t && scale_t->ne[0] == n->ne[0] &&
                        (ggml_nrows(scale_t) == 1 || ggml_nrows(scale_t) == ggml_nrows(n))) {
                        owned.push_back(mul_idx);
                        owned.push_back(add_idx);
                        const ggml_tensor* mod_out = ggml_graph_node(cgraph, add_idx);
                        int mod_idx = add_idx;
                        const ggml_tensor* shift_t = nullptr;
                        int sh_idx = find_single_consumer(mod_out, mod_idx);
                        if (sh_idx >= 0) {
                            const ggml_tensor* shn = ggml_graph_node(cgraph, sh_idx);
                            if (shn->op == GGML_OP_ADD && (shn->src[0] == mod_out || shn->src[1] == mod_out)) {
                                const ggml_tensor* cand_sh = (shn->src[0] == mod_out) ? shn->src[1] : shn->src[0];
                                if (cand_sh && cand_sh->ne[0] == n->ne[0] &&
                                    ggml_nrows(cand_sh) == ggml_nrows(scale_t)) {
                                    shift_t = cand_sh;
                                    owned.push_back(sh_idx);
                                    mod_out = shn;
                                    mod_idx = sh_idx;
                                }
                            }
                        }
                        SdGraphSegment seg;
                        seg.kind = SdGraphSegment::Kind::AdaLNZero;
                        seg.input = n->src[0];
                        seg.output = mod_out;
                        seg.adaln_rms = (n->op == GGML_OP_RMS_NORM);
                        seg.eps = op_param_f32(n, 0);
                        if (seg.eps <= 0.0f) seg.eps = 1e-6f;
                        seg.adaln_norm_w = nw;
                        seg.adaln_norm_b = nb;
                        seg.adaln_scale = scale_t;
                        seg.adaln_shift = shift_t;
                        std::sort(owned.begin(), owned.end());
                        seg.owned_nodes = std::move(owned);
                        seg.last_node_idx = seg.owned_nodes.back();
                        for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
                        raw_segs.push_back(std::move(seg));
                        continue;
                    }
                }
            }
        }

        // 5. GatedResidual: ADD(residual, MUL(x, gate)) or ADD(residual, MUL(x, TANH(gate)))
        if (n->op == GGML_OP_MUL && n->src[0] && n->src[1] && n->type == GGML_TYPE_F32 &&
            (n->ne[0] % 16) == 0 && ggml_nrows(n) >= 4) {
            const ggml_tensor* x_t = n->src[0];
            const ggml_tensor* g_t = n->src[1];
            if (g_t->ne[0] == n->ne[0] &&
                (ggml_nrows(g_t) == 1 || ggml_nrows(g_t) == ggml_nrows(n))) {
                int add_idx = find_single_consumer(n, i);
                if (add_idx >= 0) {
                    const ggml_tensor* an = ggml_graph_node(cgraph, add_idx);
                    if (an->op == GGML_OP_ADD && (an->src[0] == n || an->src[1] == n)) {
                        const ggml_tensor* res_t = (an->src[0] == n) ? an->src[1] : an->src[0];
                        if (res_t && res_t->ne[0] == n->ne[0] && ggml_nrows(res_t) == ggml_nrows(n)) {
                            std::vector<int> owned = {i, add_idx};
                            bool use_tanh = false;
                            const ggml_tensor* raw_gate = g_t;
                            auto git = idx_of.find(g_t);
                            if (git != idx_of.end() && !claimed[static_cast<size_t>(git->second)] &&
                                g_t->op == GGML_OP_UNARY && ggml_get_unary_op(g_t) == GGML_UNARY_OP_TANH &&
                                uses[g_t] == 1 && g_t->src[0]) {
                                use_tanh = true;
                                raw_gate = g_t->src[0];
                                owned.push_back(git->second);
                            }
                            SdGraphSegment seg;
                            seg.kind = SdGraphSegment::Kind::GatedResidual;
                            seg.input = x_t;
                            seg.output = an;
                            seg.gres_residual = res_t;
                            seg.gres_gate = raw_gate;
                            seg.gres_tanh = use_tanh;
                            std::sort(owned.begin(), owned.end());
                            seg.owned_nodes = std::move(owned);
                            seg.last_node_idx = seg.owned_nodes.back();
                            for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
                            raw_segs.push_back(std::move(seg));
                            continue;
                        }
                    }
                }
            }
        }

        // 6. JointAttention: GGML_OP_FLASH_ATTN_EXT(Q, K, V, [mask])
        if (n->op == GGML_OP_FLASH_ATTN_EXT && n->src[0] && n->src[1] && n->src[2] &&
            n->src[4] == nullptr && n->src[5] == nullptr &&
            n->src[0]->ne[0] == n->src[1]->ne[0] && n->src[0]->ne[0] == n->src[2]->ne[0] &&
            n->src[0]->ne[0] <= 512 && (n->src[0]->ne[0] % 8) == 0 &&
            n->src[0]->ne[1] >= 1 && n->src[1]->ne[1] >= 1 && n->src[0]->ne[2] >= 1) {
            SdGraphSegment seg;
            seg.kind = SdGraphSegment::Kind::JointAttention;
            seg.output = n;
            seg.attn_q = n->src[0];
            seg.attn_k = n->src[1];
            seg.attn_v = n->src[2];
            seg.attn_mask = n->src[3];
            seg.attn_scale = op_param_f32(n, 0);
            if (seg.attn_scale == 0.0f) {
                seg.attn_scale = 1.0f / std::sqrt(static_cast<float>(n->src[0]->ne[0]));
            }
            seg.owned_nodes = {i};
            seg.last_node_idx = i;
            claimed[static_cast<size_t>(i)] = 1u;
            raw_segs.push_back(std::move(seg));
            continue;
        }

        // 7. Linear2D: Quantized DQ2 or Dense BF16/F16/F32 MUL_MAT [+ optional ADD bias]
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1] &&
            n->type == GGML_TYPE_F32 && n->src[1]->type == GGML_TYPE_F32 &&
            n->src[0]->ne[2] == 1 && n->src[0]->ne[3] == 1 &&
            n->src[0]->buffer && n->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            const uint32_t K = static_cast<uint32_t>(n->src[0]->ne[0]);
            const uint32_t N_out = static_cast<uint32_t>(n->src[0]->ne[1]);
            const uint32_t M = static_cast<uint32_t>(ggml_nrows(n->src[1]));
            const bool is_dq2 = is_repackable_weight(n->src[0]);
            const bool is_dense = (n->src[0]->type == GGML_TYPE_BF16 ||
                                   n->src[0]->type == GGML_TYPE_F16 ||
                                   n->src[0]->type == GGML_TYPE_F32) &&
                                  (K % 16u) == 0 && K >= 16u;
            if ((is_dq2 || is_dense) && (M >= 4u || (static_cast<uint64_t>(N_out) * K >= 262144ULL))) {
                std::vector<int> owned = {i};
                const ggml_tensor* cur = n;
                const ggml_tensor* bias = nullptr;
                int badd_idx = find_single_consumer(cur, i);
                if (badd_idx >= 0) {
                    const ggml_tensor* badd = ggml_graph_node(cgraph, badd_idx);
                    if (badd->op == GGML_OP_ADD && badd->src[0] == cur &&
                        badd->src[1] && badd->src[1]->ne[0] == N_out &&
                        ggml_nrows(badd->src[1]) == 1 && badd->src[1]->type == GGML_TYPE_F32) {
                        bias = badd->src[1];
                        owned.push_back(badd_idx);
                        cur = badd;
                    }
                }
                SdGraphSegment seg;
                seg.kind = SdGraphSegment::Kind::Linear2D;
                seg.input = n->src[1];
                seg.output = cur;
                seg.weight = n->src[0];
                seg.bias = bias;
                seg.owned_nodes = std::move(owned);
                seg.last_node_idx = seg.owned_nodes.back();
                for (int oi : seg.owned_nodes) claimed[static_cast<size_t>(oi)] = 1u;
                raw_segs.push_back(std::move(seg));
                continue;
            }
        }
    }

    if (raw_segs.empty()) return false;

    // Pass 2: Upgrade consecutive GN1(+SiLU) -> Conv1(3x3) [+ temb] -> GN2(+SiLU) -> Conv2(3x3) [+ skip/1x1_shortcut]
    // into a single FusedResNet2D launch!
    std::unordered_map<const ggml_tensor*, size_t> seg_by_out;
    for (size_t s = 0; s < raw_segs.size(); ++s) {
        seg_by_out[raw_segs[s].output] = s;
    }
    std::vector<uint8_t> merged(raw_segs.size(), 0u);
    for (size_t s2 = 0; s2 < raw_segs.size(); ++s2) {
        if (merged[s2] || raw_segs[s2].kind != SdGraphSegment::Kind::FusedConv2D) continue;
        const auto& c2 = raw_segs[s2];
        if (c2.act != DiffusionActKind::None || c2.sh != 1 || c2.sw != 1 || c2.ph != 1 || c2.pw != 1 ||
            c2.dh != 1 || c2.dw != 1 || c2.weight->ne[0] != 3 || c2.weight->ne[1] != 3 ||
            c2.input->ne[3] != 1) continue;

        auto it_gn2 = seg_by_out.find(c2.input);
        if (it_gn2 == seg_by_out.end() || merged[it_gn2->second]) continue;
        const size_t s_gn2 = it_gn2->second;
        const auto& gn2 = raw_segs[s_gn2];
        if (gn2.kind != SdGraphSegment::Kind::FusedGroupNorm2D || gn2.act != DiffusionActKind::Silu ||
            uses[gn2.output] != 1) continue;

        const ggml_tensor* c1_out = gn2.input;
        const ggml_tensor* temb_t = nullptr;
        int temb_add_idx = -1;
        if (gn2.input->op == GGML_OP_ADD && uses[gn2.input] == 1) {
            auto ait = idx_of.find(gn2.input);
            if (ait != idx_of.end() && !claimed[static_cast<size_t>(ait->second)]) {
                const ggml_tensor* a0 = gn2.input->src[0];
                const ggml_tensor* a1 = gn2.input->src[1];
                if (seg_by_out.count(a0) && is_1d_channel_broadcast(a1, c2.weight->ne[3])) {
                    c1_out = a0;
                    temb_t = peel_reshape_view(a1);
                    temb_add_idx = ait->second;
                } else if (seg_by_out.count(a1) && is_1d_channel_broadcast(a0, c2.weight->ne[3])) {
                    c1_out = a1;
                    temb_t = peel_reshape_view(a0);
                    temb_add_idx = ait->second;
                }
            }
        }

        auto it_c1 = seg_by_out.find(c1_out);
        if (it_c1 == seg_by_out.end() || merged[it_c1->second]) continue;
        const size_t s_c1 = it_c1->second;
        const auto& c1 = raw_segs[s_c1];
        if (c1.kind != SdGraphSegment::Kind::FusedConv2D || c1.act != DiffusionActKind::None ||
            c1.sh != 1 || c1.sw != 1 || c1.ph != 1 || c1.pw != 1 || c1.dh != 1 || c1.dw != 1 ||
            c1.weight->ne[0] != 3 || c1.weight->ne[1] != 3 || uses[c1.output] != 1) continue;

        auto it_gn1 = seg_by_out.find(c1.input);
        if (it_gn1 == seg_by_out.end() || merged[it_gn1->second]) continue;
        const size_t s_gn1 = it_gn1->second;
        const auto& gn1 = raw_segs[s_gn1];
        if (gn1.kind != SdGraphSegment::Kind::FusedGroupNorm2D || gn1.act != DiffusionActKind::Silu ||
            uses[gn1.output] != 1) continue;

        const uint32_t IC = static_cast<uint32_t>(gn1.input->ne[2]);
        const uint32_t OC = static_cast<uint32_t>(c2.weight->ne[3]);
        if ((IC % 16u) != 0 || (OC % 16u) != 0) continue;

        int res_add_idx = find_single_consumer(c2.output, c2.last_node_idx);
        if (res_add_idx < 0 || claimed[static_cast<size_t>(res_add_idx)]) continue;
        const ggml_tensor* res_add = ggml_graph_node(cgraph, res_add_idx);
        if (res_add->op != GGML_OP_ADD) continue;
        const ggml_tensor* skip_in = (res_add->src[0] == c2.output) ? res_add->src[1] : res_add->src[0];

        const ggml_tensor* sc_w = nullptr;
        const ggml_tensor* sc_b = nullptr;
        size_t s_sc = raw_segs.size();
        if (skip_in == gn1.input) {
            if (IC != OC) continue;
        } else {
            auto it_sc = seg_by_out.find(skip_in);
            if (it_sc == seg_by_out.end() || merged[it_sc->second]) continue;
            const auto& sc = raw_segs[it_sc->second];
            if (sc.kind != SdGraphSegment::Kind::FusedConv2D || sc.input != gn1.input ||
                sc.act != DiffusionActKind::None || sc.weight->ne[0] != 1 || sc.weight->ne[1] != 1 ||
                sc.sh != 1 || sc.sw != 1 || sc.ph != 0 || sc.pw != 0 || uses[sc.output] != 1) {
                continue;
            }
            s_sc = it_sc->second;
            sc_w = sc.weight;
            sc_b = sc.bias;
        }

        SdGraphSegment rn;
        rn.kind = SdGraphSegment::Kind::FusedResNet2D;
        rn.input = gn1.input;
        rn.output = res_add;
        rn.rn_gn1_w = gn1.gn_gamma;
        rn.rn_gn1_b = gn1.gn_beta;
        rn.rn_gn1_groups = gn1.num_groups;
        rn.rn_gn1_eps = gn1.eps;
        rn.rn_c1_w = c1.weight;
        rn.rn_c1_b = c1.bias;
        rn.rn_temb = temb_t;
        rn.rn_gn2_w = gn2.gn_gamma;
        rn.rn_gn2_b = gn2.gn_beta;
        rn.rn_gn2_groups = gn2.num_groups;
        rn.rn_gn2_eps = gn2.eps;
        rn.rn_c2_w = c2.weight;
        rn.rn_c2_b = c2.bias;
        rn.rn_sc_w = sc_w;
        rn.rn_sc_b = sc_b;

        auto append_owned = [&](const std::vector<int>& v) {
            rn.owned_nodes.insert(rn.owned_nodes.end(), v.begin(), v.end());
        };
        append_owned(gn1.owned_nodes);
        append_owned(c1.owned_nodes);
        if (temb_add_idx >= 0) rn.owned_nodes.push_back(temb_add_idx);
        append_owned(gn2.owned_nodes);
        append_owned(c2.owned_nodes);
        if (s_sc < raw_segs.size()) append_owned(raw_segs[s_sc].owned_nodes);
        rn.owned_nodes.push_back(res_add_idx);
        std::sort(rn.owned_nodes.begin(), rn.owned_nodes.end());
        rn.last_node_idx = rn.owned_nodes.back();

        merged[s_gn1] = merged[s_c1] = merged[s_gn2] = merged[s2] = 1u;
        if (s_sc < raw_segs.size()) merged[s_sc] = 1u;
        out.push_back(std::move(rn));
    }

    for (size_t s = 0; s < raw_segs.size(); ++s) {
        if (!merged[s]) out.push_back(std::move(raw_segs[s]));
    }
    return !out.empty();
}

// ============================================================================
// 1/2/4-Core NPU Execution of Matched Diffusion / 2D Vision Segments
// ============================================================================

#ifdef CV84X6_ENABLE_BMLIB

inline void upload_bf16_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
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

inline void upload_f32_to_ion(IonBuffer& ion, uint64_t off, const float* src, size_t n, bool mmap) {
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

inline void download_bf16_from_ion(IonBuffer& ion, uint64_t off, float* dst, size_t n, bool mmap) {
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

inline void upload_tensor_as_bf16(IonBuffer& ion, uint64_t off, const ggml_tensor* src, size_t n, bool mmap) {
    if (n == 0) return;
    if (mmap && src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src)) {
        const ggml_tensor* base = src->view_src ? src->view_src : src;
        if (base->buffer && !ggml_backend_buffer_is_host(base->buffer)) {
            if (auto* bctx = g_buf_reg().find(base->buffer)) {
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
                        ion.flush(off, n * sizeof(uint16_t));
                        return;
                    }
                }
            }
        }
    }
    auto v = fetch_tensor_as_f32_flat(src);
    upload_bf16_to_ion(ion, off, v.data(), n, mmap);
}

inline void download_bf16_to_tensor(IonBuffer& ion, uint64_t off, const ggml_tensor* dst, size_t n, bool mmap) {
    if (n == 0) return;
    if (mmap && dst && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst)) {
        const ggml_tensor* base = dst->view_src ? dst->view_src : dst;
        if (base->buffer && !ggml_backend_buffer_is_host(base->buffer)) {
            if (auto* bctx = g_buf_reg().find(base->buffer)) {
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

inline bool execute_sd_segment_npu(Cv84x6BackendContext& ctx, SdRuntimeState& st,
                                   const SdGraphSegment& seg) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return false;
    const bool mmap = ctx.opt_mmap_ion;
    const uint64_t topo_hash =
        (static_cast<uint64_t>(rt->topology().core_start) << 8) | rt->topology().num_cores;

    switch (seg.kind) {
        case SdGraphSegment::Kind::FusedConv2D: {
            const uint32_t IW = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(seg.input->ne[1]);
            const uint32_t IC = static_cast<uint32_t>(seg.input->ne[2]);
            const uint32_t N = static_cast<uint32_t>(seg.input->ne[3]);
            const uint32_t KW = static_cast<uint32_t>(seg.weight->ne[0]);
            const uint32_t KH = static_cast<uint32_t>(seg.weight->ne[1]);
            const uint32_t OC = static_cast<uint32_t>(seg.weight->ne[3]);
            if (N == 0 || IC == 0 || OC == 0 || (seg.dh != 1u || seg.dw != 1u)) return false;

            Conv2dConfig cfg;
            cfg.N = N;
            cfg.IC = IC;
            cfg.IH = IH;
            cfg.IW = IW;
            cfg.OC = OC;
            cfg.KH = KH;
            cfg.KW = KW;
            cfg.stride_h = seg.sh;
            cfg.stride_w = seg.sw;
            cfg.pad_top = seg.ph;
            cfg.pad_bottom = seg.ph;
            cfg.pad_left = seg.pw;
            cfg.pad_right = seg.pw;
            cfg.dil_h = seg.dh;
            cfg.dil_w = seg.dw;
            cfg.input_is_nchw = true;
            cfg.output_is_nchw = true;
            cfg.is_quantized = false;
            cfg.has_bias = (seg.bias != nullptr);
            cfg.post_act = seg.act;
            cfg.tag_in = kTagSdAct;
            cfg.tag_out = kTagSdAct;
            cfg.tag_scratch = kTagSdAct;
            cfg.tag_weight = kTagSdWeight;
            cfg.tag_bias = kTagSdAux;
            cfg.emit_end_barrier = true;

            auto sp = plan_conv2d_scratch(cfg);
            if (sp.OH == 0 || sp.OW == 0) return false;

            uint32_t oc_pad = 0, k_pad = 0;
            auto w_ion = st.get_or_pack_conv_weight(*rt, seg.weight, IC, OC, KH, KW, mmap, oc_pad, k_pad);

            uint64_t off = 0;
            const size_t in_elems = static_cast<size_t>(N) * IC * IH * IW;
            const size_t out_elems = static_cast<size_t>(N) * OC * sp.OH * sp.OW;
            cfg.offset_in = off;
            off += align_up_sz(in_elems * sizeof(uint16_t), 256u);
            cfg.offset_out = off;
            off += align_up_sz(out_elems * sizeof(uint16_t), 256u);
            cfg.offset_nhwc_in = off;
            off += sp.nhwc_in_bytes;
            cfg.offset_im2col = off;
            off += sp.im2col_bytes;
            cfg.offset_nhwc_out = off;
            off += sp.nhwc_out_bytes;
            cfg.offset_weight = 0;
            cfg.offset_bias = 0;

            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_in, seg.input, in_elems, mmap);

            IonBuffer* aux_ptr = nullptr;
            if (cfg.has_bias) {
                auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
                b_f32.resize(sp.oc_pad, 0.0f);
                aux_ptr = &st.ensure_aux_ion(*rt, b_f32.size() * sizeof(float), mmap);
                upload_f32_to_ion(*aux_ptr, 0, b_f32.data(), b_f32.size(), mmap);
            }

            uint64_t pk = hash_mix(0xC02D0001ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(IC) << 32) |
                                  (static_cast<uint64_t>(IH) << 16) | IW);
            pk = hash_mix(pk, (static_cast<uint64_t>(OC) << 32) | (static_cast<uint64_t>(KH) << 16) | KW);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.stride_h) << 24) | (static_cast<uint64_t>(cfg.stride_w) << 16) |
                                  (static_cast<uint64_t>(cfg.pad_top) << 8) | cfg.pad_left);
            pk = hash_mix(pk, (cfg.has_bias ? 16ULL : 0ULL) | static_cast<uint64_t>(cfg.post_act));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_conv2d_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            req.inputs.push_back({w_ion->device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
            if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_conv2d_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_out, seg.output, out_elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::FusedGroupNorm2D: {
            const uint32_t W = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t H = static_cast<uint32_t>(seg.input->ne[1]);
            const uint32_t C = static_cast<uint32_t>(seg.input->ne[2]);
            const uint32_t N = static_cast<uint32_t>(seg.input->ne[3]);
            if (N == 0 || C == 0 || (C % seg.num_groups) != 0) return false;

            const bool has_affine = (seg.gn_gamma != nullptr || seg.gn_beta != nullptr);
            GroupNorm2dConfig cfg;
            cfg.N = N;
            cfg.C = C;
            cfg.H = H;
            cfg.W = W;
            cfg.num_groups = seg.num_groups;
            cfg.eps = seg.eps;
            cfg.has_affine = has_affine;
            cfg.post_act = seg.act;
            cfg.tag_input = kTagSdAct;
            cfg.tag_output = kTagSdAct;
            cfg.tag_weight = kTagSdAux;
            cfg.tag_bias = kTagSdAux;
            cfg.weight_role = PatchRole::None;
            cfg.bias_role = PatchRole::None;
            cfg.emit_end_barrier = true;

            const size_t elems = static_cast<size_t>(N) * C * H * W;
            cfg.offset_input = 0;
            cfg.offset_output = align_up_sz(elems * sizeof(uint16_t), 256u);
            const size_t act_need = cfg.offset_output + align_up_sz(elems * sizeof(uint16_t), 256u);

            auto& act_ion = st.ensure_act_ion(*rt, act_need, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_input, seg.input, elems, mmap);

            IonBuffer* aux_ptr = nullptr;
            if (has_affine) {
                cfg.offset_weight = 0;
                cfg.offset_bias = align_up_sz(C * sizeof(float), 256u);
                const size_t need = cfg.offset_bias + align_up_sz(C * sizeof(float), 256u);
                aux_ptr = &st.ensure_aux_ion(*rt, need, mmap);
                std::vector<float> gw = seg.gn_gamma ? fetch_tensor_as_f32_flat(seg.gn_gamma) : std::vector<float>(C, 1.0f);
                std::vector<float> gb = seg.gn_beta ? fetch_tensor_as_f32_flat(seg.gn_beta) : std::vector<float>(C, 0.0f);
                upload_f32_to_ion(*aux_ptr, cfg.offset_weight, gw.data(), C, mmap);
                upload_f32_to_ion(*aux_ptr, cfg.offset_bias, gb.data(), C, mmap);
            }

            uint32_t eps_bits = 0;
            std::memcpy(&eps_bits, &cfg.eps, sizeof(eps_bits));
            uint64_t pk = hash_mix(0x62020002ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(N) << 48) | (static_cast<uint64_t>(C) << 32) |
                                  (static_cast<uint64_t>(H) << 16) | W);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.num_groups) << 32) | eps_bits);
            pk = hash_mix(pk, (has_affine ? 16ULL : 0ULL) | static_cast<uint64_t>(cfg.post_act));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_groupnorm_2d_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_groupnorm_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_output, seg.output, elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::FusedResNet2D: {
            const uint32_t W = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t H = static_cast<uint32_t>(seg.input->ne[1]);
            const uint32_t IC = static_cast<uint32_t>(seg.input->ne[2]);
            const uint32_t OC = static_cast<uint32_t>(seg.rn_c2_w->ne[3]);

            const uint64_t wk = hash_mix(
                hash_mix(reinterpret_cast<uintptr_t>(seg.rn_c1_w->data),
                         reinterpret_cast<uintptr_t>(seg.rn_c2_w->data)),
                seg.rn_sc_w ? reinterpret_cast<uintptr_t>(seg.rn_sc_w->data) : 0x5151ULL);

            const uint32_t c1_oc_pad = align_up_u32(OC, 16u), c1_k_pad = align_up_u32(9u * IC, 16u);
            const uint32_t c2_oc_pad = align_up_u32(OC, 16u), c2_k_pad = align_up_u32(9u * OC, 16u);
            const uint32_t sc_oc_pad = align_up_u32(OC, 16u), sc_k_pad = align_up_u32(IC, 16u);
            const uint64_t off_c1_w = 0;
            const uint64_t off_c2_w = align_up_sz(static_cast<size_t>(c1_oc_pad) * c1_k_pad * 2u, 256u);
            uint64_t w_total = off_c2_w + align_up_sz(static_cast<size_t>(c2_oc_pad) * c2_k_pad * 2u, 256u);
            uint64_t off_sc_w = 0;
            if (seg.rn_sc_w) {
                off_sc_w = w_total;
                w_total += align_up_sz(static_cast<size_t>(sc_oc_pad) * sc_k_pad * 2u, 256u);
            }

            std::shared_ptr<IonBuffer> w_ion;
            auto wit = st.weight_cache.find(wk);
            if (wit != st.weight_cache.end()) {
                w_ion = wit->second.ion;
            } else {
                std::vector<uint16_t> c1_w, c2_w, sc_w;
                repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_c1_w).data(),
                                                 3, 3, IC, OC, c1_k_pad, c1_oc_pad, c1_w);
                repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_c2_w).data(),
                                                 3, 3, OC, OC, c2_k_pad, c2_oc_pad, c2_w);
                w_ion = std::make_shared<IonBuffer>(rt->alloc_ion(align_up_sz(w_total, 4096u)));
                w_ion->upload(c1_w.data(), c1_w.size() * 2u, off_c1_w);
                w_ion->upload(c2_w.data(), c2_w.size() * 2u, off_c2_w);
                if (seg.rn_sc_w) {
                    repack_conv2d_weight_f32_to_bf16(fetch_tensor_as_f32_flat(seg.rn_sc_w).data(),
                                                     1, 1, IC, OC, sc_k_pad, sc_oc_pad, sc_w);
                    w_ion->upload(sc_w.data(), sc_w.size() * 2u, off_sc_w);
                }
                st.insert_cached_weight(wk, w_ion, seg.rn_c1_w->buffer, OC, IC, align_up_sz(w_total, 4096u));
            }

            ResNetBlock2dConfig cfg;
            cfg.N = 1;
            cfg.H = H;
            cfg.W = W;
            cfg.IC = IC;
            cfg.OC = OC;
            cfg.num_groups = seg.rn_gn1_groups;
            cfg.eps = seg.rn_gn1_eps;
            cfg.has_temb = (seg.rn_temb != nullptr);
            cfg.has_shortcut = (seg.rn_sc_w != nullptr);
            cfg.tag_act = kTagSdAct;
            cfg.tag_temb = kTagSdAux;
            cfg.emit_end_barrier = true;

            cfg.conv1.N = 1; cfg.conv1.IC = IC; cfg.conv1.IH = H; cfg.conv1.IW = W;
            cfg.conv1.OC = OC; cfg.conv1.KH = 3; cfg.conv1.KW = 3;
            cfg.conv1.stride_h = 1; cfg.conv1.stride_w = 1;
            cfg.conv1.pad_top = cfg.conv1.pad_bottom = cfg.conv1.pad_left = cfg.conv1.pad_right = 1;
            cfg.conv1.has_bias = (seg.rn_c1_b != nullptr);
            cfg.conv1.tag_in = kTagSdAct; cfg.conv1.tag_out = kTagSdAct; cfg.conv1.tag_scratch = kTagSdAct;
            cfg.conv1.tag_weight = kTagSdWeight; cfg.conv1.tag_bias = kTagSdAux;
            cfg.conv1.offset_weight = off_c1_w;

            cfg.conv2 = cfg.conv1;
            cfg.conv2.IC = OC;
            cfg.conv2.has_bias = (seg.rn_c2_b != nullptr);
            cfg.conv2.offset_weight = off_c2_w;

            auto sp1 = plan_conv2d_scratch(cfg.conv1);
            auto sp2 = plan_conv2d_scratch(cfg.conv2);

            uint64_t off = 0;
            const size_t in_elems = static_cast<size_t>(IC) * H * W;
            const size_t out_elems = static_cast<size_t>(OC) * H * W;
            cfg.offset_in = off; off += align_up_sz(in_elems * 2u, 256u);
            cfg.offset_h1 = off; off += align_up_sz(in_elems * 2u, 256u);
            cfg.offset_h2 = off; off += align_up_sz(out_elems * 2u, 256u);
            cfg.offset_h3 = off; off += align_up_sz(out_elems * 2u, 256u);
            cfg.offset_skip = off; off += align_up_sz(out_elems * 2u, 256u);
            cfg.offset_out = off; off += align_up_sz(out_elems * 2u, 256u);
            const uint64_t off_nhwc_in = off; off += std::max(sp1.nhwc_in_bytes, sp2.nhwc_in_bytes);
            const uint64_t off_im2col = off; off += std::max(sp1.im2col_bytes, sp2.im2col_bytes);
            const uint64_t off_nhwc_out = off; off += std::max(sp1.nhwc_out_bytes, sp2.nhwc_out_bytes);

            cfg.conv1.offset_nhwc_in = off_nhwc_in;
            cfg.conv1.offset_im2col = off_im2col;
            cfg.conv1.offset_nhwc_out = off_nhwc_out;
            cfg.conv2.offset_nhwc_in = off_nhwc_in;
            cfg.conv2.offset_im2col = off_im2col;
            cfg.conv2.offset_nhwc_out = off_nhwc_out;

            const bool gn1_aff = (seg.rn_gn1_w != nullptr || seg.rn_gn1_b != nullptr);
            const bool gn2_aff = (seg.rn_gn2_w != nullptr || seg.rn_gn2_b != nullptr);
            cfg.norm1.N = 1; cfg.norm1.C = IC; cfg.norm1.H = H; cfg.norm1.W = W;
            cfg.norm1.num_groups = seg.rn_gn1_groups; cfg.norm1.eps = seg.rn_gn1_eps;
            cfg.norm1.has_affine = gn1_aff; cfg.norm1.post_act = DiffusionActKind::Silu;
            cfg.norm1.tag_input = kTagSdAct; cfg.norm1.tag_output = kTagSdAct;
            cfg.norm1.tag_weight = kTagSdAux; cfg.norm1.tag_bias = kTagSdAux;
            cfg.norm1.weight_role = PatchRole::None; cfg.norm1.bias_role = PatchRole::None;

            cfg.norm2 = cfg.norm1;
            cfg.norm2.C = OC;
            cfg.norm2.num_groups = seg.rn_gn2_groups; cfg.norm2.eps = seg.rn_gn2_eps;
            cfg.norm2.has_affine = gn2_aff;

            if (cfg.has_shortcut) {
                cfg.shortcut.N = 1; cfg.shortcut.IC = IC; cfg.shortcut.IH = H; cfg.shortcut.IW = W;
                cfg.shortcut.OC = OC; cfg.shortcut.KH = 1; cfg.shortcut.KW = 1;
                cfg.shortcut.stride_h = 1; cfg.shortcut.stride_w = 1;
                cfg.shortcut.pad_top = cfg.shortcut.pad_bottom = cfg.shortcut.pad_left = cfg.shortcut.pad_right = 0;
                cfg.shortcut.has_bias = (seg.rn_sc_b != nullptr);
                cfg.shortcut.tag_in = kTagSdAct; cfg.shortcut.tag_out = kTagSdAct; cfg.shortcut.tag_scratch = kTagSdAct;
                cfg.shortcut.tag_weight = kTagSdWeight; cfg.shortcut.tag_bias = kTagSdAux;
                cfg.shortcut.offset_weight = off_sc_w;
                cfg.shortcut.offset_nhwc_in = off_nhwc_in;
                cfg.shortcut.offset_nhwc_out = off_nhwc_out;
            }

            uint64_t aoff = 0;
            auto reserve_f32 = [&](bool en, uint32_t cnt, uint64_t& dst_off) {
                if (en) { dst_off = aoff; aoff += align_up_sz(cnt * sizeof(float), 256u); }
            };
            reserve_f32(gn1_aff, IC, cfg.norm1.offset_weight);
            reserve_f32(gn1_aff, IC, cfg.norm1.offset_bias);
            reserve_f32(cfg.conv1.has_bias, OC, cfg.conv1.offset_bias);
            reserve_f32(cfg.has_temb, OC, cfg.offset_temb);
            reserve_f32(gn2_aff, OC, cfg.norm2.offset_weight);
            reserve_f32(gn2_aff, OC, cfg.norm2.offset_bias);
            reserve_f32(cfg.conv2.has_bias, OC, cfg.conv2.offset_bias);
            reserve_f32(cfg.has_shortcut && cfg.shortcut.has_bias, OC, cfg.shortcut.offset_bias);

            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_in, seg.input, in_elems, mmap);

            auto& aux_ion = st.ensure_aux_ion(*rt, std::max<uint64_t>(aoff, 256u), mmap);
            if (gn1_aff) {
                auto w1 = seg.rn_gn1_w ? fetch_tensor_as_f32_flat(seg.rn_gn1_w) : std::vector<float>(IC, 1.0f);
                auto b1 = seg.rn_gn1_b ? fetch_tensor_as_f32_flat(seg.rn_gn1_b) : std::vector<float>(IC, 0.0f);
                upload_f32_to_ion(aux_ion, cfg.norm1.offset_weight, w1.data(), IC, mmap);
                upload_f32_to_ion(aux_ion, cfg.norm1.offset_bias, b1.data(), IC, mmap);
            }
            if (cfg.conv1.has_bias) upload_f32_to_ion(aux_ion, cfg.conv1.offset_bias, fetch_tensor_as_f32_flat(seg.rn_c1_b).data(), OC, mmap);
            if (cfg.has_temb) upload_f32_to_ion(aux_ion, cfg.offset_temb, fetch_tensor_as_f32_flat(seg.rn_temb).data(), OC, mmap);
            if (gn2_aff) {
                auto w2 = seg.rn_gn2_w ? fetch_tensor_as_f32_flat(seg.rn_gn2_w) : std::vector<float>(OC, 1.0f);
                auto b2 = seg.rn_gn2_b ? fetch_tensor_as_f32_flat(seg.rn_gn2_b) : std::vector<float>(OC, 0.0f);
                upload_f32_to_ion(aux_ion, cfg.norm2.offset_weight, w2.data(), OC, mmap);
                upload_f32_to_ion(aux_ion, cfg.norm2.offset_bias, b2.data(), OC, mmap);
            }
            if (cfg.conv2.has_bias) upload_f32_to_ion(aux_ion, cfg.conv2.offset_bias, fetch_tensor_as_f32_flat(seg.rn_c2_b).data(), OC, mmap);
            if (cfg.has_shortcut && cfg.shortcut.has_bias) {
                upload_f32_to_ion(aux_ion, cfg.shortcut.offset_bias, fetch_tensor_as_f32_flat(seg.rn_sc_b).data(), OC, mmap);
            }

            uint64_t pk = hash_mix(0x9E52E703ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(IC) << 48) | (static_cast<uint64_t>(OC) << 32) |
                                  (static_cast<uint64_t>(H) << 16) | W);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.norm1.num_groups) << 16) | cfg.norm2.num_groups);
            const uint64_t flags = (cfg.has_temb ? 1ULL : 0ULL) | (cfg.has_shortcut ? 2ULL : 0ULL) |
                                   (gn1_aff ? 4ULL : 0ULL) | (gn2_aff ? 8ULL : 0ULL) |
                                   (cfg.conv1.has_bias ? 16ULL : 0ULL) | (cfg.conv2.has_bias ? 32ULL : 0ULL) |
                                   ((cfg.has_shortcut && cfg.shortcut.has_bias) ? 64ULL : 0ULL);
            pk = hash_mix(pk, flags);

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_resnet_block_2d_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            req.inputs.push_back({w_ion->device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
            req.inputs.push_back({aux_ion.device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_resnet_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_out, seg.output, out_elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::Upsample2D: {
            Upsample2dConfig cfg;
            cfg.N = static_cast<uint32_t>(seg.input->ne[3]);
            cfg.C = static_cast<uint32_t>(seg.input->ne[2]);
            cfg.IH = static_cast<uint32_t>(seg.input->ne[1]);
            cfg.IW = static_cast<uint32_t>(seg.input->ne[0]);
            cfg.OH = static_cast<uint32_t>(seg.output->ne[1]);
            cfg.OW = static_cast<uint32_t>(seg.output->ne[0]);
            cfg.mode = seg.up_mode;
            cfg.align_corners = seg.up_align_corners;
            cfg.tag_in = kTagSdAct;
            cfg.tag_out = kTagSdAct;
            cfg.tag_scratch = kTagSdAct;
            cfg.tag_weights = kTagSdAux;
            cfg.emit_end_barrier = true;

            const size_t in_elems = static_cast<size_t>(cfg.N) * cfg.C * cfg.IH * cfg.IW;
            const size_t out_elems = static_cast<size_t>(cfg.N) * cfg.C * cfg.OH * cfg.OW;
            uint64_t off = 0;
            cfg.offset_in = off; off += align_up_sz(in_elems * 2u, 256u);
            cfg.offset_out = off; off += align_up_sz(out_elems * 2u, 256u);
            if (cfg.mode == UpsampleMode2d::Bilinear) {
                cfg.offset_scratch = off;
                off += align_up_sz(static_cast<size_t>(cfg.N) * cfg.C * cfg.OH * cfg.IW * 2u, 256u);
            }

            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_in, seg.input, in_elems, mmap);

            IonBuffer* aux_ptr = nullptr;
            if (cfg.mode == UpsampleMode2d::Bilinear) {
                std::vector<uint16_t> bh, bw;
                fill_upsample_2d_bilinear_weights(cfg.IH, cfg.IW, cfg.OH, cfg.OW, cfg.align_corners, bh, bw);
                cfg.offset_bh = 0;
                cfg.offset_bw = align_up_sz(bh.size() * 2u, 256u);
                const size_t need = cfg.offset_bw + align_up_sz(bw.size() * 2u, 256u);
                aux_ptr = &st.ensure_aux_ion(*rt, need, mmap);
                aux_ptr->upload(bh.data(), bh.size() * 2u, cfg.offset_bh);
                aux_ptr->upload(bw.data(), bw.size() * 2u, cfg.offset_bw);
            }

            uint64_t pk = hash_mix(0x095A0004ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.N) << 48) | (static_cast<uint64_t>(cfg.C) << 32) |
                                  (static_cast<uint64_t>(cfg.IH) << 16) | cfg.IW);
            pk = hash_mix(pk, (static_cast<uint64_t>(cfg.OH) << 32) | (static_cast<uint64_t>(cfg.OW) << 16) |
                                  (static_cast<uint64_t>(cfg.mode) << 1) | (cfg.align_corners ? 1ULL : 0ULL));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_upsample_2d_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_upsample_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_out, seg.output, out_elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::AdaLNZero: {
            const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
            AdaLnZeroConfig cfg;
            cfg.M = M;
            cfg.hidden = H;
            cfg.eps = seg.eps;
            cfg.norm_kind = seg.adaln_rms ? DiffusionNormKind::RmsNorm : DiffusionNormKind::LayerNorm;
            cfg.has_weight = (seg.adaln_norm_w != nullptr);
            cfg.has_bias = (!seg.adaln_rms && seg.adaln_norm_b != nullptr);
            cfg.has_scale = true;
            cfg.has_shift = (seg.adaln_shift != nullptr);
            cfg.per_token_mod = (ggml_nrows(seg.adaln_scale) == M && M > 1u);
            cfg.mod_is_fp32 = true;
            cfg.tag_input = kTagSdAct;
            cfg.tag_output = kTagSdAct;
            cfg.tag_weight = kTagSdAux;
            cfg.tag_bias = kTagSdAux;
            cfg.tag_mod = kTagSdAux;
            cfg.weight_role = PatchRole::None;
            cfg.bias_role = PatchRole::None;
            cfg.emit_end_barrier = true;

            const size_t elems = static_cast<size_t>(M) * H;
            cfg.offset_input = 0;
            cfg.offset_output = align_up_sz(elems * 2u, 256u);
            auto& act_ion = st.ensure_act_ion(*rt, cfg.offset_output + align_up_sz(elems * 2u, 256u), mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_input, seg.input, elems, mmap);

            uint64_t aoff = 0;
            const size_t mod_elems = cfg.per_token_mod ? elems : static_cast<size_t>(H);
            cfg.offset_scale = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u);
            if (cfg.has_shift) { cfg.offset_shift = aoff; aoff += align_up_sz(mod_elems * sizeof(float), 256u); }
            if (cfg.has_weight) { cfg.offset_weight = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }
            if (cfg.has_bias) { cfg.offset_bias = aoff; aoff += align_up_sz(H * sizeof(float), 256u); }

            auto& aux_ion = st.ensure_aux_ion(*rt, aoff, mmap);
            upload_f32_to_ion(aux_ion, cfg.offset_scale, fetch_tensor_as_f32_flat(seg.adaln_scale).data(), mod_elems, mmap);
            if (cfg.has_shift) upload_f32_to_ion(aux_ion, cfg.offset_shift, fetch_tensor_as_f32_flat(seg.adaln_shift).data(), mod_elems, mmap);
            if (cfg.has_weight) upload_f32_to_ion(aux_ion, cfg.offset_weight, fetch_tensor_as_f32_flat(seg.adaln_norm_w).data(), H, mmap);
            if (cfg.has_bias) upload_f32_to_ion(aux_ion, cfg.offset_bias, fetch_tensor_as_f32_flat(seg.adaln_norm_b).data(), H, mmap);

            uint32_t eps_bits = 0;
            std::memcpy(&eps_bits, &cfg.eps, sizeof(eps_bits));
            uint64_t pk = hash_mix(0xADA10005ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
            pk = hash_mix(pk, eps_bits);
            const uint64_t fl = (seg.adaln_rms ? 1ULL : 0ULL) | (cfg.has_weight ? 2ULL : 0ULL) |
                                (cfg.has_bias ? 4ULL : 0ULL) | (cfg.has_shift ? 8ULL : 0ULL) |
                                (cfg.per_token_mod ? 16ULL : 0ULL);
            pk = hash_mix(pk, fl);

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_adaln_zero_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            req.inputs.push_back({aux_ion.device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_adaln_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_output, seg.output, elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::GatedResidual: {
            const uint32_t H = static_cast<uint32_t>(seg.input->ne[0]);
            const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
            GatedResidualConfig cfg;
            cfg.M = M;
            cfg.hidden = H;
            cfg.per_token_gate = (ggml_nrows(seg.gres_gate) == M && M > 1u);
            cfg.gate_is_fp32 = true;
            cfg.apply_tanh = seg.gres_tanh;
            cfg.tag_residual = kTagSdAct;
            cfg.tag_x = kTagSdAct;
            cfg.tag_gate = kTagSdAux;
            cfg.tag_output = kTagSdAct;
            cfg.emit_end_barrier = true;

            const size_t elems = static_cast<size_t>(M) * H;
            uint64_t off = 0;
            cfg.offset_residual = off; off += align_up_sz(elems * 2u, 256u);
            cfg.offset_x = off; off += align_up_sz(elems * 2u, 256u);
            cfg.offset_output = off; off += align_up_sz(elems * 2u, 256u);

            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_residual, seg.gres_residual, elems, mmap);
            upload_tensor_as_bf16(act_ion, cfg.offset_x, seg.input, elems, mmap);

            const size_t g_elems = cfg.per_token_gate ? elems : static_cast<size_t>(H);
            auto& aux_ion = st.ensure_aux_ion(*rt, g_elems * sizeof(float), mmap);
            upload_f32_to_ion(aux_ion, 0, fetch_tensor_as_f32_flat(seg.gres_gate).data(), g_elems, mmap);

            uint64_t pk = hash_mix(0x6A7E0006ULL, topo_hash);
            pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | H);
            pk = hash_mix(pk, (cfg.per_token_gate ? 1ULL : 0ULL) | (cfg.apply_tanh ? 2ULL : 0ULL));

            auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                emit_gated_residual_4core(cmd, cfg);
            });

            MultiFullnetRequest req;
            req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            req.inputs.push_back({aux_ion.device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
            req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
            prog.fill_request(req);
            rt->launch_sync(req);
            ctx.stats.multi_fullnet_launches++;
            st.stats.npu_gated_res_calls++;

            download_bf16_to_tensor(act_ion, cfg.offset_output, seg.output, elems, mmap);
            return true;
        }

        case SdGraphSegment::Kind::JointAttention: {
            // GGML FLASH_ATTN_EXT: Q [D, S_q, H_q, B], K [D, S_kv, H_kv, B], V [D, S_kv, H_kv, B]
            // GGML output: [D, H_q, S_q, B] (already token-major!)
            const uint32_t D = static_cast<uint32_t>(seg.attn_q->ne[0]);
            const uint32_t S_q = static_cast<uint32_t>(seg.attn_q->ne[1]);
            const uint32_t H_q = static_cast<uint32_t>(seg.attn_q->ne[2]);
            const uint32_t B = static_cast<uint32_t>(seg.attn_q->ne[3]);
            const uint32_t S_kv = static_cast<uint32_t>(seg.attn_k->ne[1]);
            const uint32_t H_kv = static_cast<uint32_t>(seg.attn_k->ne[2]);
            if (D == 0 || S_q == 0 || S_kv == 0 || H_q == 0 || H_kv == 0 || (H_q % H_kv) != 0) return false;
            if (seg.attn_mask != nullptr && (seg.attn_mask->ne[2] != 1 || seg.attn_mask->ne[3] != 1)) return false;

            // Bound per-launch FlashAttention tile count per core so 1/2/4-core launches stay
            // well under hardware cmd_id limits (< ~150K BDC cmds, < 20 MiB/core, < 1s/launch).
            const uint32_t num_cores = rt->topology().num_cores;
            const uint32_t heads_per_core = std::max<uint32_t>(1u, (H_q + num_cores - 1u) / num_cores);
            const uint32_t kv_tiles = std::max<uint32_t>(1u, (S_kv + 63u) / 64u);
            const uint32_t max_q_tiles = std::max<uint32_t>(1u, 3072u / (heads_per_core * kv_tiles));
            const uint32_t q_chunk_cap = std::min<uint32_t>(S_q, max_q_tiles * 64u);

            auto sp_max = plan_joint_attention_scratch(q_chunk_cap, S_kv, H_kv, D, seg.attn_mask != nullptr);
            const size_t q_chunk_max_elems = static_cast<size_t>(q_chunk_cap) * H_q * D;
            const size_t kv_b_elems = static_cast<size_t>(S_kv) * H_kv * D;
            const size_t out_b_elems = static_cast<size_t>(S_q) * H_q * D;

            uint64_t off = 0;
            const uint64_t off_q = off; off += align_up_sz(q_chunk_max_elems * 2u, 256u);
            const uint64_t off_k = off; off += align_up_sz(kv_b_elems * 2u, 256u);
            const uint64_t off_v = off; off += align_up_sz(kv_b_elems * 2u, 256u);
            const uint64_t off_out = off; off += align_up_sz(q_chunk_max_elems * 2u, 256u);
            const uint64_t off_k_scratch = off; off += sp_max.k_scratch_bytes;
            const uint64_t off_v_scratch = off; off += sp_max.v_scratch_bytes;
            auto& act_ion = st.ensure_act_ion(*rt, off, mmap);

            uint64_t aoff = 0;
            const uint64_t off_tail_mask = aoff; aoff += sp_max.tail_mask_bytes;
            const uint64_t off_attn_mask = aoff;
            if (seg.attn_mask != nullptr) {
                aoff += sp_max.attn_mask_bytes;
            }
            auto& aux_ion = st.ensure_aux_ion(*rt, aoff, mmap);
            const uint32_t tail_valid = ((S_kv % sp_max.b_kv) == 0u) ? sp_max.b_kv : (S_kv % sp_max.b_kv);
            std::vector<float> tail_mask(sp_max.b_kv, 0.0f);
            for (uint32_t c = tail_valid; c < sp_max.b_kv; ++c) tail_mask[c] = -1e9f;
            upload_f32_to_ion(aux_ion, off_tail_mask, tail_mask.data(), sp_max.b_kv, mmap);

            std::vector<float> full_mask_all;
            if (seg.attn_mask != nullptr) {
                auto m_f32 = fetch_tensor_as_f32_flat(seg.attn_mask);
                const size_t m_cols = static_cast<size_t>(seg.attn_mask->ne[0]);
                const size_t m_rows = static_cast<size_t>(seg.attn_mask->ne[1]);
                full_mask_all.assign(static_cast<size_t>(S_q) * sp_max.s_kv_pad, -1e9f);
                for (uint32_t iq = 0; iq < S_q; ++iq) {
                    const float* mr = m_f32.data() + (iq % m_rows) * m_cols;
                    float* dst = full_mask_all.data() + static_cast<size_t>(iq) * sp_max.s_kv_pad;
                    for (uint32_t ik = 0; ik < S_kv; ++ik) {
                        const float mv = (ik < m_cols) ? mr[ik] : -1e9f;
                        dst[ik] = (!std::isfinite(mv) || mv < -1e8f) ? -1e9f : mv;
                    }
                }
            }

            uint32_t sc_bits = 0;
            std::memcpy(&sc_bits, &seg.attn_scale, sizeof(sc_bits));

            auto q_all = fetch_tensor_as_f32_flat(seg.attn_q);
            auto k_all = fetch_tensor_as_f32_flat(seg.attn_k);
            auto v_all = fetch_tensor_as_f32_flat(seg.attn_v);
            std::vector<float> q_tok(static_cast<size_t>(S_q) * H_q * D);
            std::vector<float> k_tok(kv_b_elems), v_tok(kv_b_elems);
            std::vector<float> out_all(static_cast<size_t>(B) * out_b_elems);

            for (uint32_t b = 0; b < B; ++b) {
                // Transpose head-major [H, S, D] -> token-major [S, H, D]
                const float* qb = q_all.data() + b * static_cast<size_t>(S_q) * H_q * D;
                for (uint32_t h = 0; h < H_q; ++h) {
                    for (uint32_t s = 0; s < S_q; ++s) {
                        std::memcpy(q_tok.data() + (static_cast<size_t>(s) * H_q + h) * D,
                                    qb + (static_cast<size_t>(h) * S_q + s) * D, D * sizeof(float));
                    }
                }
                const float* kb = k_all.data() + b * kv_b_elems;
                const float* vb = v_all.data() + b * kv_b_elems;
                for (uint32_t h = 0; h < H_kv; ++h) {
                    for (uint32_t s = 0; s < S_kv; ++s) {
                        std::memcpy(k_tok.data() + (static_cast<size_t>(s) * H_kv + h) * D,
                                    kb + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
                        std::memcpy(v_tok.data() + (static_cast<size_t>(s) * H_kv + h) * D,
                                    vb + (static_cast<size_t>(h) * S_kv + s) * D, D * sizeof(float));
                    }
                }
                upload_bf16_to_ion(act_ion, off_k, k_tok.data(), kv_b_elems, mmap);
                upload_bf16_to_ion(act_ion, off_v, v_tok.data(), kv_b_elems, mmap);

                for (uint32_t q0 = 0; q0 < S_q; q0 += q_chunk_cap) {
                    const uint32_t cur_sq = std::min(q_chunk_cap, S_q - q0);
                    const size_t cur_q_elems = static_cast<size_t>(cur_sq) * H_q * D;

                    JointAttentionConfig cfg;
                    cfg.S_q = cur_sq;
                    cfg.S_kv = S_kv;
                    cfg.n_heads = H_q;
                    cfg.n_kv_heads = H_kv;
                    cfg.head_dim = D;
                    cfg.attn_scale = seg.attn_scale;
                    cfg.has_attn_mask = (seg.attn_mask != nullptr);
                    cfg.tag_act = kTagSdAct;
                    cfg.tag_dynamic = kTagSdAux;
                    cfg.offset_q = off_q;
                    cfg.offset_k = off_k;
                    cfg.offset_v = off_v;
                    cfg.offset_out = off_out;
                    cfg.offset_k_scratch = off_k_scratch;
                    cfg.offset_v_scratch = off_v_scratch;
                    cfg.offset_tail_mask = off_tail_mask;
                    cfg.offset_attn_mask = off_attn_mask;
                    cfg.emit_end_barrier = true;

                    uint64_t pk = hash_mix(0xA77E0007ULL, topo_hash);
                    pk = hash_mix(pk, (static_cast<uint64_t>(cur_sq) << 32) | S_kv);
                    pk = hash_mix(pk, (static_cast<uint64_t>(H_q) << 32) | (static_cast<uint64_t>(H_kv) << 16) | D);
                    pk = hash_mix(pk, (static_cast<uint64_t>(sc_bits) << 1) | (cfg.has_attn_mask ? 1ULL : 0ULL));
                    pk = hash_mix(pk, off_out ^ (off_k_scratch << 1));

                    auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                        emit_joint_attention_4core(cmd, cfg);
                    });

                    upload_bf16_to_ion(act_ion, off_q, q_tok.data() + static_cast<size_t>(q0) * H_q * D, cur_q_elems, mmap);
                    if (cfg.has_attn_mask) {
                        upload_f32_to_ion(aux_ion, off_attn_mask,
                                          full_mask_all.data() + static_cast<size_t>(q0) * sp_max.s_kv_pad,
                                          static_cast<size_t>(cur_sq) * sp_max.s_kv_pad, mmap);
                    }

                    MultiFullnetRequest req;
                    req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                    req.inputs.push_back({aux_ion.device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
                    req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                    prog.fill_request(req);
                    rt->launch_sync(req);
                    ctx.stats.multi_fullnet_launches++;
                    st.stats.npu_attn_calls++;

                    download_bf16_from_ion(act_ion, off_out,
                                           out_all.data() + b * out_b_elems + static_cast<size_t>(q0) * H_q * D,
                                           cur_q_elems, mmap);
                }
            }
            store_f32_to_tensor(seg.output, out_all);
            return true;
        }

        case SdGraphSegment::Kind::Linear2D: {
            const uint32_t K = static_cast<uint32_t>(seg.weight->ne[0]);
            const uint32_t N_out = static_cast<uint32_t>(seg.weight->ne[1]);
            const uint32_t M = static_cast<uint32_t>(ggml_nrows(seg.input));
            if (M == 0 || K == 0 || N_out == 0) return false;

            Cv84x6BufferContext* wbuf = g_buf_reg().find(seg.weight->buffer);
            if (!wbuf) return false;

            const bool is_dq2 = is_repackable_weight(seg.weight);
            RepackedTensorInfo rmeta;
            bool has_repacked = false;
            if (is_dq2) {
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto rit = wbuf->repacked_map.find(wbuf->offset_of(seg.weight));
                if (rit != wbuf->repacked_map.end()) {
                    rmeta = rit->second;
                    has_repacked = true;
                }
            }

            if (is_dq2 && has_repacked) {
                const uint32_t n_pad = align_up_u32(N_out, 16u);
                const size_t in_elems = static_cast<size_t>(M) * K;
                const size_t out_elems = static_cast<size_t>(M) * N_out;
                const uint64_t off_in = 0;
                const uint64_t off_out = align_up_sz(in_elems * 2u, 256u);
                const size_t act_need = off_out + align_up_sz(static_cast<size_t>(M) * n_pad * 2u, 256u);
                auto& act_ion = st.ensure_act_ion(*rt, act_need, mmap);
                upload_tensor_as_bf16(act_ion, off_in, seg.input, in_elems, mmap);

                const bool fuse_bias_npu = (seg.bias != nullptr && (N_out % 16u) == 0);
                IonBuffer* aux_ptr = nullptr;
                std::vector<float> b_host;
                if (seg.bias) {
                    b_host = fetch_tensor_as_f32_flat(seg.bias);
                    if (fuse_bias_npu) {
                        aux_ptr = &st.ensure_aux_ion(*rt, b_host.size() * sizeof(float), mmap);
                        upload_f32_to_ion(*aux_ptr, 0, b_host.data(), b_host.size(), mmap);
                    }
                }

                uint64_t pk = hash_mix(0xD0210008ULL, topo_hash);
                pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | K);
                pk = hash_mix(pk, (static_cast<uint64_t>(N_out) << 32) | (rmeta.weight_bits << 16) |
                                      (rmeta.group_size << 4) | (fuse_bias_npu ? 1ULL : 0ULL));
                pk = hash_mix(pk, rmeta.w_offset);
                pk = hash_mix(pk, rmeta.q_offset ^ (static_cast<uint64_t>(rmeta.sym_zp_bf16) << 40));

                auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                    Dq2MatMulConfig mm;
                    mm.M = M;
                    mm.K = K;
                    mm.N = N_out;
                    mm.weight_bits = rmeta.weight_bits;
                    mm.group_size = rmeta.group_size;
                    mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
                    mm.tag_input = kTagSdAct;
                    mm.offset_input = off_in;
                    mm.tag_output = kTagSdAct;
                    mm.offset_output = off_out;
                    mm.tag_weight = kTagLayerWeights;
                    mm.offset_weight = rmeta.w_offset;
                    mm.tag_scale_zp = kTagLayerWeights;
                    mm.offset_scale_zp = rmeta.q_offset;
                    mm.emit_barriers = true;
                    emit_dq2_matmul_4core(cmd, mm);

                    if (fuse_bias_npu) {
                        BiasAddConfig ba;
                        ba.M = M;
                        ba.N = N_out;
                        ba.tag_input = kTagSdAct;
                        ba.offset_input = off_out;
                        ba.tag_bias = kTagSdAux;
                        ba.offset_bias = 0;
                        ba.tag_output = kTagSdAct;
                        ba.offset_output = off_out;
                        ba.bias_role = PatchRole::None;
                        ba.emit_end_barrier = true;
                        emit_bias_add_4core(cmd, ba);
                    }
                });

                MultiFullnetRequest req;
                req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
                if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
                req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                prog.fill_request(req);
                rt->launch_sync(req);
                ctx.stats.multi_fullnet_launches++;
                st.stats.npu_linear_dq2_calls++;

                if (!seg.bias || fuse_bias_npu) {
                    download_bf16_to_tensor(act_ion, off_out, seg.output, out_elems, mmap);
                } else {
                    std::vector<float> out_f32(out_elems);
                    download_bf16_from_ion(act_ion, off_out, out_f32.data(), out_elems, mmap);
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t n = 0; n < N_out; ++n) {
                            out_f32[static_cast<size_t>(m) * N_out + n] += b_host[n];
                        }
                    }
                    store_f32_to_tensor(seg.output, out_f32);
                }
                return true;
            }

            if (seg.weight->type == GGML_TYPE_BF16 || seg.weight->type == GGML_TYPE_F16 ||
                seg.weight->type == GGML_TYPE_F32) {
                uint32_t n_pad = 0, k_pad = 0;
                auto w_ion = st.get_or_pack_linear_bf16(*rt, seg.weight, N_out, K, mmap, n_pad, k_pad);

                const size_t in_pad_elems = static_cast<size_t>(M) * k_pad;
                const size_t out_pad_elems = static_cast<size_t>(M) * n_pad;
                const uint64_t off_in = 0;
                const uint64_t off_out = align_up_sz(in_pad_elems * 2u, 256u);
                auto& act_ion = st.ensure_act_ion(*rt, off_out + align_up_sz(out_pad_elems * 2u, 256u), mmap);

                if (k_pad == K) {
                    upload_tensor_as_bf16(act_ion, off_in, seg.input, in_pad_elems, mmap);
                } else {
                    auto x_f32 = fetch_tensor_as_f32_flat(seg.input);
                    std::vector<float> xp(in_pad_elems, 0.0f);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy(xp.data() + static_cast<size_t>(m) * k_pad,
                                    x_f32.data() + static_cast<size_t>(m) * K, K * sizeof(float));
                    }
                    upload_bf16_to_ion(act_ion, off_in, xp.data(), in_pad_elems, mmap);
                }

                IonBuffer* aux_ptr = nullptr;
                if (seg.bias) {
                    auto b_f32 = fetch_tensor_as_f32_flat(seg.bias);
                    b_f32.resize(n_pad, 0.0f);
                    aux_ptr = &st.ensure_aux_ion(*rt, b_f32.size() * sizeof(float), mmap);
                    upload_f32_to_ion(*aux_ptr, 0, b_f32.data(), b_f32.size(), mmap);
                }

                uint64_t pk = hash_mix(0xBF160009ULL, topo_hash);
                pk = hash_mix(pk, (static_cast<uint64_t>(M) << 32) | k_pad);
                pk = hash_mix(pk, (static_cast<uint64_t>(n_pad) << 1) | (seg.bias ? 1ULL : 0ULL));

                auto& prog = st.get_or_build_program(*rt, pk, mmap, [&](MultiCoreCmdBuffer& cmd) {
                    Bf16MatMulConfig mm;
                    mm.M = M;
                    mm.K = k_pad;
                    mm.N = n_pad;
                    mm.tag_input = kTagSdAct;
                    mm.offset_input = off_in;
                    mm.tag_output = kTagSdAct;
                    mm.offset_output = off_out;
                    mm.tag_weight = kTagSdWeight;
                    mm.offset_weight = 0;
                    mm.emit_barriers = true;
                    emit_bf16_matmul_4core(cmd, mm);

                    if (seg.bias) {
                        BiasAddConfig ba;
                        ba.M = M;
                        ba.N = n_pad;
                        ba.tag_input = kTagSdAct;
                        ba.offset_input = off_out;
                        ba.tag_bias = kTagSdAux;
                        ba.offset_bias = 0;
                        ba.tag_output = kTagSdAct;
                        ba.offset_output = off_out;
                        ba.bias_role = PatchRole::None;
                        ba.emit_end_barrier = true;
                        emit_bias_add_4core(cmd, ba);
                    }
                });

                MultiFullnetRequest req;
                req.inputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                req.inputs.push_back({w_ion->device_addr(), make_tagged_addr(kTagSdWeight, 0), 0});
                if (aux_ptr) req.inputs.push_back({aux_ptr->device_addr(), make_tagged_addr(kTagSdAux, 0), 0});
                req.outputs.push_back({act_ion.device_addr(), make_tagged_addr(kTagSdAct, 0), 0});
                prog.fill_request(req);
                rt->launch_sync(req);
                ctx.stats.multi_fullnet_launches++;
                st.stats.npu_linear_bf16_calls++;

                if (n_pad == N_out) {
                    download_bf16_to_tensor(act_ion, off_out, seg.output, out_pad_elems, mmap);
                } else {
                    std::vector<float> out_pad(out_pad_elems);
                    download_bf16_from_ion(act_ion, off_out, out_pad.data(), out_pad_elems, mmap);
                    std::vector<float> out_crop(static_cast<size_t>(M) * N_out);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy(out_crop.data() + static_cast<size_t>(m) * N_out,
                                    out_pad.data() + static_cast<size_t>(m) * n_pad, N_out * sizeof(float));
                    }
                    store_f32_to_tensor(seg.output, out_crop);
                }
                return true;
            }
            return false;
        }
    }
    return false;
}

#endif // CV84X6_ENABLE_BMLIB

inline bool try_execute_diffusion_2d_graph(Cv84x6BackendContext& ctx, ggml_cgraph* cgraph,
                                           enum ggml_status& out_status) {
    if (env_flag("CV84X6_NO_SD_FUSION")) return false;
    std::vector<SdGraphSegment> segs;
    if (!plan_diffusion_2d_segments(cgraph, segs)) return false;

    auto& st = get_state(&ctx);
    st.stats.graphs_matched++;

    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (ctx.debug && st.stats.graphs_matched <= 4) {
        std::fprintf(stderr, "[cv84x6-sd] matched diffusion/2D graph: segments=%zu n_nodes=%d\n",
                     segs.size(), n_nodes);
    }

    std::vector<int> owner(static_cast<size_t>(n_nodes), -1);
    for (size_t s = 0; s < segs.size(); ++s) {
        for (int idx : segs[s].owned_nodes) {
            if (idx >= 0 && idx < n_nodes) owner[static_cast<size_t>(idx)] = static_cast<int>(s);
        }
    }

    for (int i = 0; i < n_nodes; ++i) {
        const int seg_id = owner[static_cast<size_t>(i)];
        if (seg_id >= 0) {
            const auto& seg = segs[static_cast<size_t>(seg_id)];
            if (i != seg.last_node_idx) continue;
            if (seg.output && !(seg.output->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
            bool ok = false;
#ifdef CV84X6_ENABLE_BMLIB
            try {
                ok = execute_sd_segment_npu(ctx, st, seg);
            } catch (const std::invalid_argument& e) {
                if (ctx.debug) {
                    std::fprintf(stderr, "[cv84x6-sd] segment kind=%d unsupported geometry fallback (%s)\n",
                                 static_cast<int>(seg.kind), e.what());
                }
                ok = false;
            } catch (const std::exception& e) {
                // Never swallow hardware/runtime launch failures into silent retry loops (which can trip
                // the kernel driver's 16-timeout degraded mailbox latch); fail fast cleanly!
                std::fprintf(stderr, "[cv84x6-sd] fatal NPU runtime error on segment kind=%d: %s\n",
                             static_cast<int>(seg.kind), e.what());
                out_status = GGML_STATUS_FAILED;
                return true;
            }
#endif
            if (!ok) {
                for (int oi : seg.owned_nodes) {
                    st.stats.cpu_fallback_ops++;
                    auto fst = execute_fallback_node(ctx.stats, ggml_graph_node(cgraph, oi));
                    if (fst != GGML_STATUS_SUCCESS) {
                        out_status = fst;
                        return true;
                    }
                }
            }
        } else {
            st.stats.cpu_fallback_ops++;
            auto fst = execute_fallback_node(ctx.stats, ggml_graph_node(cgraph, i));
            if (fst != GGML_STATUS_SUCCESS) {
                out_status = fst;
                return true;
            }
        }
    }

    out_status = GGML_STATUS_SUCCESS;
    return true;
}

} // namespace sd_exec
