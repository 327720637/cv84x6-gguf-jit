#include "vision.hpp"
#include "vision_request.hpp"
#include "conversion.hpp"
#include "half_pair.hpp"
#include "tensor.hpp"
#include "workers.hpp"
#include "bf16_neon.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend {

namespace {

constexpr size_t kMaxVisionHalfPacks = 32u;

uint64_t hash_vision_half_parts(const std::vector<HalfProjection>& parts) {
    uint64_t h = 0x56495448414C4631ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(parts.size());
    for (const auto& p : parts) {
        mix(p.source);
        mix(p.dest);
        mix((static_cast<uint64_t>(p.rows) << 32) | p.width);
    }
    return h;
}

} // namespace

VisionHalfPackHandle pack_vision_half_cached(BufferContext& wbuf, BareRuntime& rt,
                                             const std::vector<HalfProjection>& parts, bool mmap) {
    if (parts.empty()) return {};
    for (const auto& p : parts) {
        if (!p.width || !p.rows || p.source > wbuf.size || (p.source % 2u) != 0 ||
            uint64_t(p.rows) * p.width > (wbuf.size - p.source) / 2u ||
            uint64_t(p.rows) * p.width > (SIZE_MAX - p.dest) / 2u) {
            return {};
        }
    }
    const size_t total_bytes = parts.back().end(/*pair=*/false);
    if (total_bytes == 0) return {};

    const uint64_t key = hash_vision_half_parts(parts);
    bool overflow_fallback = false;
    {
        std::lock_guard<std::mutex> lk(wbuf.mu);
        if (!wbuf.half_terms) {
            wbuf.bf16_converted_weights.clear();
            wbuf.half_terms = std::make_shared<IonBuffer>();
        }
        auto it = wbuf.bf16_converted_weights.find(key);
        if (it != wbuf.bf16_converted_weights.end() && it->second.valid() &&
            it->second.size() >= total_bytes) {
            return {it->second.device_addr(), {}};
        }
        overflow_fallback = (wbuf.bf16_converted_weights.size() >= kMaxVisionHalfPacks);
    }
    if (overflow_fallback) {
        auto packed = wbuf.pack_half(rt, parts, /*pair=*/false, mmap);
        return {packed ? packed->device_addr() : 0ULL, std::move(packed)};
    }

    IonBuffer packed = rt.alloc_ion(total_bytes);
    const auto* src = mmap ? static_cast<const uint16_t*>(wbuf.ion.map()) : nullptr;
    auto* dst = mmap ? static_cast<uint16_t*>(packed.map()) : nullptr;
    if (src && dst) {
        if (parts.size() >= 4u) {
            g_thread_pool().parallel_for(parts.size(), 1u, [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    const auto& p = parts[i];
                    const uint64_t nbytes = uint64_t(p.rows) * p.width * sizeof(uint16_t);
                    wbuf.ion.invalidate(p.source, nbytes);
                    detail::round_half_weights(src + p.source / 2u, dst + p.dest / 2u,
                                               size_t(p.rows) * p.width);
                    packed.flush(p.dest, nbytes);
                }
            });
        } else {
            for (const auto& p : parts) {
                const uint64_t nbytes = uint64_t(p.rows) * p.width * sizeof(uint16_t);
                wbuf.ion.invalidate(p.source, nbytes);
                g_thread_pool().parallel_for(p.rows, 32u, [&](size_t r0, size_t r1) {
                    const size_t elem_off = r0 * p.width;
                    const size_t elem_cnt = (r1 - r0) * p.width;
                    detail::round_half_weights(src + p.source / 2u + elem_off,
                                               dst + p.dest / 2u + elem_off, elem_cnt);
                });
                packed.flush(p.dest, nbytes);
            }
        }
    } else {
        std::vector<uint16_t> input, output;
        for (const auto& p : parts) {
            for (uint32_t start = 0; start < p.rows;) {
                const uint32_t rows = std::min(p.rows - start, std::max(1u, 65536u / p.width));
                const uint64_t off = uint64_t(start) * p.width * sizeof(uint16_t);
                const size_t elems = size_t(rows) * p.width;
                input.resize(elems);
                output.resize(elems);
                wbuf.ion.download(input.data(), elems * sizeof(uint16_t), p.source + off);
                detail::round_half_weights(input.data(), output.data(), elems);
                packed.upload(output.data(), elems * sizeof(uint16_t), p.dest + off);
                start += rows;
            }
        }
    }

    std::lock_guard<std::mutex> lk(wbuf.mu);
    if (!wbuf.half_terms) {
        wbuf.bf16_converted_weights.clear();
        wbuf.half_terms = std::make_shared<IonBuffer>();
    }
    auto [it, inserted] = wbuf.bf16_converted_weights.try_emplace(key, std::move(packed));
    return {it->second.device_addr(), {}};
}

ggml_status execute_matched_vit_graph(BackendContext& ctx, const MatchedVitGraph& g) {
    const bool prof = ctx.profile;
    auto tp_vplan = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    auto layer_first_w = [](const MatchedVitLayer& l) -> const ggml_tensor* {
        if (l.is_conv2d_layer) return l.conv2d_in_proj_w;
        return l.separate_qkv ? l.q_w : l.qkv_w;
    };
    const ggml_tensor* ref_w = layer_first_w(g.layers[0]);
    if (!ref_w) return GGML_STATUS_FAILED;
    BufferContext* wbuf = find_buffer(ref_w->buffer);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& l : g.layers) {
        const ggml_tensor* fw = layer_first_w(l);
        if (!fw || fw->buffer != ref_w->buffer) return GGML_STATUS_FAILED;
    }

    if (g.has_patch_embed && g.patch_bias != nullptr) {
        if (g.patch_bias->buffer != ref_w->buffer ||
            g.patch_bias->type != GGML_TYPE_F32) {
            return GGML_STATUS_FAILED;
        }
    }
    if ((g.post_ln_w && g.post_ln_w->buffer != ref_w->buffer) ||
        (g.post_ln_b && g.post_ln_b->buffer != ref_w->buffer) ||
        (g.post_ln2_w && g.post_ln2_w->buffer != ref_w->buffer) ||
        (g.post_ln2_b && g.post_ln2_b->buffer != ref_w->buffer)) {
        return GGML_STATUS_FAILED;
    }

    VitRequest request{ctx, g, rt, wbuf, prof};
    if (!request.pack_weights(ref_w)) return GGML_STATUS_FAILED;
    if (!request.resolve_attention_masks()) return GGML_STATUS_FAILED;
    request.lookup_plan();
    if (prof) ctx.prof.vit_plan_us += us_since(tp_vplan);
    auto tp_vpre = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!request.stage_inputs()) return GGML_STATUS_FAILED;
    if (prof) ctx.prof.vit_pre_us += us_since(tp_vpre);
    return request.launch();
}

bool VitRequest::pack_weights(const ggml_tensor* ref_w) {
    // Pre-pack fused BF16 patch conv weights [H, 3*P*P] on ION (Tag 16) once per model
    // NOTE: fetch_tensor_as_f32_flat() calls read_tensor_to_host() which locks wbuf->mu;
    // NEVER hold wbuf->mu across fetch_tensor_as_f32_flat() to avoid self-deadlock.
    if (g.has_patch_embed) {
        const uint64_t pw_key = reinterpret_cast<uintptr_t>(g.patch_embd_0->data) ^
                                (g.patch_embd_1 ? (reinterpret_cast<uintptr_t>(g.patch_embd_1->data) * 0x9e3779b97f4a7c15ULL) : 0ULL);
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto it = wbuf->vit_patch_weights.find(pw_key);
            if (it != wbuf->vit_patch_weights.end()) {
                patch_w_dev_addr = it->second.device_addr();
                found = true;
            }
        }
        if (!found) {
            const size_t raw_elems = static_cast<size_t>(H) * patch_k_raw;
            const size_t n_elems = static_cast<size_t>(H) * patch_k;
            auto w0_f32 = fetch_tensor_as_f32_flat(g.patch_embd_0);
            std::vector<float> w_sum = std::move(w0_f32);
            if (g.patch_embd_1 != nullptr) {
                auto w1_f32 = fetch_tensor_as_f32_flat(g.patch_embd_1);
                for (size_t i = 0; i < raw_elems && i < w1_f32.size(); ++i) {
                    w_sum[i] += w1_f32[i];
                }
            }
            std::vector<uint16_t> w_bf16(n_elems, 0);
            if (patch_k == patch_k_raw) {
                f32_to_bf16_vec(w_sum.data(), w_bf16.data(), n_elems);
            } else {
                for (uint32_t h = 0; h < H; ++h) {
                    f32_to_bf16_range(w_sum.data() + static_cast<size_t>(h) * patch_k_raw,
                                      w_bf16.data() + static_cast<size_t>(h) * patch_k,
                                      patch_k_raw);
                }
            }
            IonBuffer pib = rt->alloc_ion(n_elems * sizeof(uint16_t));
            pib.upload(w_bf16.data(), n_elems * sizeof(uint16_t), 0);
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto [it, inserted] = wbuf->vit_patch_weights.try_emplace(pw_key, std::move(pib));
            patch_w_dev_addr = it->second.device_addr();
        }
    }

    // Only the command plan depends on S. Reuse the converted F16 weights
    // (tag 17) across all resolutions of this model, including fresh views,
    // and zero-copy reuse wbuf->repacked_map for quantized (e.g. Q8_0) weights.
    auto add_projection = [&](const ggml_tensor* t) {
        if (!t || t->buffer != ref_w->buffer ||
            !ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_is_empty(t)) return false;
        if (t->type == GGML_TYPE_BF16) return true;
        const uint64_t src = wbuf->offset_of(t);
        if (t->type == GGML_TYPE_F16) {
            if (t->ne[0] > UINT32_MAX || t->ne[1] > UINT32_MAX) return false;
            const uint64_t dest = vit_parts.empty() ? 0 : align_up_sz(vit_parts.back().end(false), 256u);
            const auto [it, inserted] = vit_indices.emplace(src, vit_parts.size());
            if (inserted)
                vit_parts.push_back({src, dest, uint32_t(t->ne[1]), uint32_t(t->ne[0])});
            else {
                const auto& prior = vit_parts[it->second];
                if (prior.width != t->ne[0] || prior.rows != t->ne[1]) return false;
            }
            return true;
        }
        if (ggml_is_quantized(t->type)) {
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto rit = wbuf->repacked_map.find(src);
            if (rit == wbuf->repacked_map.end()) return false;
            const auto& meta = rit->second;
            if (meta.orig_type != t->type || meta.K != static_cast<uint32_t>(t->ne[0]) ||
                meta.N != static_cast<uint32_t>(t->ne[1]) || meta.E != 1u) {
                return false;
            }
            vit_dq2.emplace(src, meta);
            return true;
        }
        return false;
    };
    for (const auto& l : g.layers) {
        if (l.is_conv2d_layer) {
            if (!add_projection(l.conv2d_in_proj_w) || !add_projection(l.conv2d_out_proj_w))
                return false;
        } else if (l.separate_qkv) {
            if (!add_projection(l.q_w) || !add_projection(l.k_w) || !add_projection(l.v_w))
                return false;
            if (!add_projection(l.o_w)) return false;
        } else {
            if (!add_projection(l.qkv_w) || !add_projection(l.o_w)) return false;
        }
        if (l.is_glu_ffn && !add_projection(l.ffn_gate_w)) return false;
        if (!add_projection(l.fc1_w) || !add_projection(l.fc2_w))
            return false;
    }

    // Pack tap-major spatial depthwise Conv2D weights [kh*kw, H] F32 into wbuf->transposed_conv_w (Tag 18)
    conv_w_layer_offs.assign(g.layers.size(), UINT64_MAX);
    uint64_t conv_total_b = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (!l.is_conv2d_layer || !l.conv2d_spatial_w) continue;
        conv_w_layer_offs[i] = conv_total_b;
        const uint64_t layer_b = static_cast<uint64_t>(l.conv2d_kh) * l.conv2d_kw * H * sizeof(float);
        conv_total_b = align_up(conv_total_b + layer_b, 256ULL);
    }
    if (conv_total_b > 0) {
        const uint64_t cw_key = 0xC02D5A1100000000ULL ^ g.structural_hash;
        bool cw_found = false;
        {
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto it = wbuf->transposed_conv_w.find(cw_key);
            if (it != wbuf->transposed_conv_w.end()) {
                conv_w_dev_addr = it->second.device_addr();
                cw_found = true;
            }
        }
        if (!cw_found) {
            // NEVER hold wbuf->mu across fetch_tensor_as_f32_flat()
            std::vector<uint8_t> host_cw(std::max<uint64_t>(4096ULL, conv_total_b), 0);
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& l = g.layers[i];
                if (!l.is_conv2d_layer || !l.conv2d_spatial_w) continue;
                auto raw = fetch_tensor_as_f32_flat(l.conv2d_spatial_w);
                const uint32_t taps = l.conv2d_kh * l.conv2d_kw;
                if (raw.size() < static_cast<size_t>(taps) * H) return false;
                float* dst = reinterpret_cast<float*>(host_cw.data() + conv_w_layer_offs[i]);
                for (uint32_t ch = 0; ch < H; ++ch) {
                    for (uint32_t tp = 0; tp < taps; ++tp) {
                        dst[static_cast<size_t>(tp) * H + ch] = raw[static_cast<size_t>(ch) * taps + tp];
                    }
                }
            }
            IonBuffer cw_ib = rt->alloc_ion(host_cw.size());
            cw_ib.upload(host_cw.data(), host_cw.size(), 0);
            std::lock_guard<std::mutex> lk(wbuf->mu);
            auto [it, inserted] = wbuf->transposed_conv_w.try_emplace(cw_key, std::move(cw_ib));
            conv_w_dev_addr = it->second.device_addr();
        }
    }
    if (g.has_merger && (!add_projection(g.mm0_w) || !add_projection(g.mm1_w)))
        return false;
    if (g.has_pool_proj) {
        if (!add_projection(g.mm_proj_w)) return false;
        if (g.mm_proj_b && g.mm_proj_b->buffer != ref_w->buffer) return false;
        if (g.std_bias && g.std_bias->buffer != ref_w->buffer) return false;
        if (g.std_scale && g.std_scale->buffer != ref_w->buffer) return false;
    }
    if (!vit_parts.empty()) {
        vit_pack = pack_vision_half_cached(*wbuf, *rt, vit_parts, ctx.opt_mmap_ion);
        if (vit_pack.dev_addr == 0) return false;
    }
    return true;
}

bool VitRequest::resolve_attention_masks() {
    resolved_chunk_lens.assign(g.layers.size(), {});
    std::unordered_map<const ggml_tensor*, std::vector<uint32_t>> parsed_masks;

    auto parse_block_diag_mask = [&](const ggml_tensor* mask_t, std::vector<uint32_t>& out_chunks) -> bool {
        out_chunks.clear();
        if (!mask_t || !ggml_is_contiguous(mask_t) ||
            mask_t->ne[0] != static_cast<int64_t>(S) || mask_t->ne[1] != static_cast<int64_t>(S) ||
            mask_t->ne[2] != 1 || mask_t->ne[3] != 1) {
            return false;
        }
        const size_t mask_elems = static_cast<size_t>(S) * S;
        std::vector<float> mf32_buf;
        std::vector<uint16_t> mf16_buf;
        if (mask_t->type == GGML_TYPE_F32) {
            mf32_buf.resize(mask_elems);
            if (!read_tensor_to_host(mask_t, mf32_buf.data(), mask_elems * sizeof(float))) return false;
        } else if (mask_t->type == GGML_TYPE_F16) {
            mf16_buf.resize(mask_elems);
            if (!read_tensor_to_host(mask_t, mf16_buf.data(), mask_elems * sizeof(uint16_t))) return false;
        } else {
            return false;
        }
        const float* mf32 = mf32_buf.empty() ? nullptr : mf32_buf.data();
        const uint16_t* mf16 = mf16_buf.empty() ? nullptr : mf16_buf.data();
        auto mask_val = [&](size_t idx) -> float {
            return mf32 ? mf32[idx] : ggml_fp16_to_fp32(mf16[idx]);
        };
        auto is_masked_out = [](float v) -> bool {
            return !std::isnan(v) && (v <= -1e4f || (std::isinf(v) && v < 0.0f));
        };

        uint32_t cursor = 0;
        while (cursor < S) {
            const size_t first_row = static_cast<size_t>(cursor) * S;
            for (uint32_t c = 0; c < cursor; ++c) {
                if (!is_masked_out(mask_val(first_row + c))) return false;
            }
            uint32_t end = cursor;
            while (end < S && mask_val(first_row + end) == 0.0f) {
                ++end;
            }
            if (end == cursor) return false;
            for (uint32_t c = end; c < S; ++c) {
                if (!is_masked_out(mask_val(first_row + c))) return false;
            }
            for (uint32_t r = cursor + 1u; r < end; ++r) {
                const size_t roff = static_cast<size_t>(r) * S;
                for (uint32_t c = 0; c < cursor; ++c) {
                    if (!is_masked_out(mask_val(roff + c))) return false;
                }
                for (uint32_t c = cursor; c < end; ++c) {
                    if (mask_val(roff + c) != 0.0f) return false;
                }
                for (uint32_t c = end; c < S; ++c) {
                    if (!is_masked_out(mask_val(roff + c))) return false;
                }
            }
            out_chunks.push_back(end - cursor);
            cursor = end;
        }
        // Single full-sequence block [S] is equivalent to unmasked global attention.
        if (out_chunks.size() == 1u && out_chunks[0] == S) {
            out_chunks.clear();
        }
        return true;
    };

    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.is_conv2d_layer) continue;
        if (!l.attn_chunk_lens.empty()) {
            uint64_t sum = 0;
            for (uint32_t cl : l.attn_chunk_lens) {
                if (cl == 0) return false;
                sum += cl;
            }
            if (sum != S) return false;
            if (l.attn_chunk_lens.size() == 1u && l.attn_chunk_lens[0] == S) {
                resolved_chunk_lens[i].clear();
            } else {
                resolved_chunk_lens[i] = l.attn_chunk_lens;
            }
        } else if (l.kq_mask != nullptr) {
            auto it = parsed_masks.find(l.kq_mask);
            if (it == parsed_masks.end()) {
                std::vector<uint32_t> chunks;
                if (!parse_block_diag_mask(l.kq_mask, chunks)) return false;
                it = parsed_masks.emplace(l.kq_mask, std::move(chunks)).first;
            }
            resolved_chunk_lens[i] = it->second;
        }
    }
    return true;
}

bool VitRequest::stage_inputs() {
    act_mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(act_ion->map()) : nullptr;
    uint8_t* dyn_mapped = ctx.opt_mmap_ion ? static_cast<uint8_t*>(dyn_ion->map()) : nullptr;

    if (g.has_patch_embed) {
        // 1. Extract patches directly from raw_image [img_w, img_h, 3] F32 into BF16 [S, 3*P*P] (4-thread NEON!)
        const uint32_t P = g.patch_size;
        const uint32_t img_w = g.grid_w * P;
        const uint32_t img_h = g.grid_h * P;
        const size_t raw_elems = static_cast<size_t>(3u) * img_h * img_w;
        const float* raw_p = nullptr;
        if ((g.raw_image->buffer == nullptr || ggml_backend_buffer_is_host(g.raw_image->buffer)) &&
            g.raw_image->data != nullptr) {
            raw_p = static_cast<const float*>(g.raw_image->data);
        } else {
            ctx.host_f32_in.resize(raw_elems);
            if (!read_tensor_to_host(g.raw_image, ctx.host_f32_in.data(), raw_elems * sizeof(float))) {
                return false;
            }
            raw_p = ctx.host_f32_in.data();
        }
        const size_t patch_elems = static_cast<size_t>(S) * patch_k;
        uint16_t* dst_p = nullptr;
        if (act_mapped) {
            dst_p = reinterpret_cast<uint16_t*>(act_mapped + vplan->act_patch_in_off);
        } else {
            ctx.host_bf16_in.resize(patch_elems);
            dst_p = ctx.host_bf16_in.data();
        }
        const bool need_affine = (g.patch_in_scale != 1.0f || g.patch_in_bias != 0.0f);
        const float in_sc = g.patch_in_scale;
        const float in_bi = g.patch_in_bias;
        g_thread_pool().parallel_for(S, 16u, [&](size_t s_begin, size_t s_end) {
            std::vector<float> scaled_row(need_affine ? P : 0u);
            for (size_t s = s_begin; s < s_end; ++s) {
                uint32_t gy = 0, gx = 0;
                if (g.patch_spatial_merge_2x2) {
                    uint32_t blk = static_cast<uint32_t>(s) >> 2;
                    uint32_t sub = static_cast<uint32_t>(s) & 3u;
                    uint32_t by = blk / (g.grid_w / 2u);
                    uint32_t bx = blk % (g.grid_w / 2u);
                    gy = by * 2u + (sub >> 1);
                    gx = bx * 2u + (sub & 1u);
                } else {
                    gy = static_cast<uint32_t>(s) / g.grid_w;
                    gx = static_cast<uint32_t>(s) % g.grid_w;
                }
                uint16_t* row = dst_p + s * patch_k;
                size_t k_idx = 0;
                for (uint32_t c = 0; c < 3u; ++c) {
                    const float* ch_plane = raw_p + static_cast<size_t>(c) * img_h * img_w;
                    for (uint32_t py = 0; py < P; ++py) {
                        const float* src_row = ch_plane + static_cast<size_t>(gy * P + py) * img_w + gx * P;
                        if (need_affine) {
                            for (uint32_t px = 0; px < P; ++px) {
                                scaled_row[px] = src_row[px] * in_sc + in_bi;
                            }
                            f32_to_bf16_range(scaled_row.data(), row + k_idx, P);
                        } else {
                            f32_to_bf16_range(src_row, row + k_idx, P);
                        }
                        k_idx += P;
                    }
                }
                for (; k_idx < patch_k; ++k_idx) {
                    row[k_idx] = 0;
                }
            }
        });
        if (act_mapped) {
            act_ion->flush(vplan->act_patch_in_off, patch_elems * sizeof(uint16_t));
        } else {
            act_ion->upload(dst_p, patch_elems * sizeof(uint16_t), vplan->act_patch_in_off);
        }

        // 2. Learned position embeddings (split-2D lookup tables or bilinear interpolation) into BF16 [S, H]
        // NOTE: unlock wbuf->mu before fetch_tensor_as_f32_flat() to avoid self-deadlock.
        if (g.pos_embd != nullptr) {
            const uint64_t pe_key = reinterpret_cast<uintptr_t>(g.pos_embd->data);
            const std::vector<float>* pe_src = nullptr;
            {
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto it = wbuf->vit_pos_embd_host.find(pe_key);
                if (it != wbuf->vit_pos_embd_host.end()) {
                    pe_src = &it->second;
                }
            }
            if (!pe_src) {
                auto loaded = fetch_tensor_as_f32_flat(g.pos_embd);
                std::lock_guard<std::mutex> lk(wbuf->mu);
                auto [it, inserted] = wbuf->vit_pos_embd_host.try_emplace(pe_key, std::move(loaded));
                pe_src = &it->second;
            }
            const size_t pos_elems = static_cast<size_t>(S) * H;
            uint16_t* pos_dst = nullptr;
            if (act_mapped) {
                pos_dst = reinterpret_cast<uint16_t*>(act_mapped + vplan->act_pos_res_off);
            } else {
                ctx.host_bf16_pos.resize(pos_elems);
                pos_dst = ctx.host_bf16_pos.data();
            }
            const float* pe_data = pe_src->data();
            if (g.pos_embd_get_rows) {
                std::vector<int32_t> pos_ids(S);
                if (!read_tensor_to_host(g.pos_embd_ids, pos_ids.data(), S * sizeof(int32_t))) {
                    return false;
                }
                const int64_t n_pos_rows = g.pos_embd->ne[1];
                for (uint32_t s = 0; s < S; ++s) {
                    if (pos_ids[s] < 0 || static_cast<int64_t>(pos_ids[s]) >= n_pos_rows) {
                        return false;
                    }
                }
                g_thread_pool().parallel_for(S, 16u, [&](size_t s_begin, size_t s_end) {
                    for (size_t s = s_begin; s < s_end; ++s) {
                        const float* src_row = pe_data + static_cast<size_t>(pos_ids[s]) * H;
                        f32_to_bf16_range(src_row, pos_dst + s * H, H);
                    }
                });
            } else if (g.pos_embd_split_2d) {
                std::vector<int32_t> px_ids(S), py_ids(S);
                if (!read_tensor_to_host(g.pos_embd_ids_x, px_ids.data(), S * sizeof(int32_t)) ||
                    !read_tensor_to_host(g.pos_embd_ids_y, py_ids.data(), S * sizeof(int32_t))) {
                    return false;
                }
                const size_t pos_size = static_cast<size_t>(g.pos_embd->ne[1]);
                const float* tbl_x = pe_data;
                const float* tbl_y = pe_data + pos_size * H;
                g_thread_pool().parallel_for(S, 16u, [&](size_t s_begin, size_t s_end) {
                    std::vector<float> tmp_row(H);
                    for (size_t s = s_begin; s < s_end; ++s) {
                        const uint32_t ix = static_cast<uint32_t>(px_ids[s]);
                        const uint32_t iy = static_cast<uint32_t>(py_ids[s]);
                        const float* rx = tbl_x + static_cast<size_t>(ix) * H;
                        const float* ry = tbl_y + static_cast<size_t>(iy) * H;
                        uint32_t h = 0;
#if defined(__aarch64__)
                        for (; h + 4 <= H; h += 4) {
                            vst1q_f32(tmp_row.data() + h, vaddq_f32(vld1q_f32(rx + h), vld1q_f32(ry + h)));
                        }
#endif
                        for (; h < H; ++h) tmp_row[h] = rx[h] + ry[h];
                        f32_to_bf16_range(tmp_row.data(), pos_dst + s * H, H);
                    }
                });
            } else {
            const uint32_t n_side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(g.pos_embd->ne[1]))));
            const bool ac = g.pos_embd_align_corners;
            const bool aa = g.pos_embd_antialias;
            const float sx = ac
                                 ? ((g.grid_w > 1) ? static_cast<float>(n_side - 1) / static_cast<float>(g.grid_w - 1) : 0.0f)
                                 : (static_cast<float>(n_side) / static_cast<float>(g.grid_w));
            const float sy = ac
                                 ? ((g.grid_h > 1) ? static_cast<float>(n_side - 1) / static_cast<float>(g.grid_h - 1) : 0.0f)
                                 : (static_cast<float>(n_side) / static_cast<float>(g.grid_h));
            struct AaTap {
                uint32_t idx = 0;
                float w = 0.0f;
            };
            std::vector<std::vector<AaTap>> aa_x_taps;
            std::vector<std::vector<AaTap>> aa_y_taps;
            if (aa && !(g.grid_w == n_side && g.grid_h == n_side)) {
                auto build_aa_taps = [&](uint32_t dst_n, uint32_t src_n) {
                    const float pixel_offset = ac ? 0.0f : 0.5f;
                    const float sf = (ac && dst_n > 1u && src_n > 1u)
                                         ? (static_cast<float>(dst_n - 1u) / static_cast<float>(src_n - 1u))
                                         : (static_cast<float>(dst_n) / static_cast<float>(src_n));
                    const float support = std::max(1.0f, 1.0f / sf);
                    const float invscale = 1.0f / support;
                    std::vector<std::vector<AaTap>> taps(dst_n);
                    for (uint32_t i = 0; i < dst_n; ++i) {
                        const float coord = (static_cast<float>(i) + pixel_offset) / sf;
                        const int64_t c_min = std::max<int64_t>(static_cast<int64_t>(coord - support + pixel_offset), 0);
                        const int64_t c_max = std::min<int64_t>(static_cast<int64_t>(coord + support + pixel_offset),
                                                                static_cast<int64_t>(src_n));
                        float sum_w = 0.0f;
                        for (int64_t s = c_min; s < c_max; ++s) {
                            const float w = std::max(1.0f - std::fabs((static_cast<float>(s) - coord + pixel_offset) * invscale), 0.0f);
                            if (w > 0.0f) {
                                taps[i].push_back({static_cast<uint32_t>(s), w});
                                sum_w += w;
                            }
                        }
                        if (sum_w > 0.0f) {
                            const float inv_sum = 1.0f / sum_w;
                            for (auto& t : taps[i]) t.w *= inv_sum;
                        }
                    }
                    return taps;
                };
                aa_x_taps = build_aa_taps(g.grid_w, n_side);
                aa_y_taps = build_aa_taps(g.grid_h, n_side);
            }
            g_thread_pool().parallel_for(S, 16u, [&](size_t s_begin, size_t s_end) {
                std::vector<float> tmp_row(H);
                for (size_t s = s_begin; s < s_end; ++s) {
                    uint32_t gy = 0, gx = 0;
                    if (g.patch_spatial_merge_2x2) {
                        uint32_t blk = static_cast<uint32_t>(s) >> 2;
                        uint32_t sub = static_cast<uint32_t>(s) & 3u;
                        uint32_t by = blk / (g.grid_w / 2u);
                        uint32_t bx = blk % (g.grid_w / 2u);
                        gy = by * 2u + (sub >> 1);
                        gx = bx * 2u + (sub & 1u);
                    } else {
                        gy = static_cast<uint32_t>(s) / g.grid_w;
                        gx = static_cast<uint32_t>(s) % g.grid_w;
                    }
                    uint16_t* out_row = pos_dst + s * H;
                    if (g.grid_w == n_side && g.grid_h == n_side) {
                        const float* r = pe_data + static_cast<size_t>(gy * n_side + gx) * H;
                        f32_to_bf16_range(r, out_row, H);
                    } else if (aa) {
                        std::fill(tmp_row.begin(), tmp_row.end(), 0.0f);
                        const auto& yt = aa_y_taps[gy];
                        const auto& xt = aa_x_taps[gx];
                        for (const auto& ty : yt) {
                            const size_t y_off = static_cast<size_t>(ty.idx) * n_side;
                            for (const auto& tx : xt) {
                                const float wt = ty.w * tx.w;
                                const float* p = pe_data + (y_off + tx.idx) * H;
                                uint32_t h = 0;
#if defined(__aarch64__)
                                const float32x4_t vw = vdupq_n_f32(wt);
                                for (; h + 4 <= H; h += 4) {
                                    vst1q_f32(tmp_row.data() + h,
                                              vmlaq_f32(vld1q_f32(tmp_row.data() + h), vld1q_f32(p + h), vw));
                                }
#endif
                                for (; h < H; ++h) tmp_row[h] += wt * p[h];
                            }
                        }
                        f32_to_bf16_range(tmp_row.data(), out_row, H);
                    } else {
                        float fy = ac ? (gy * sy) : ((gy + 0.5f) * sy - 0.5f);
                        float fx = ac ? (gx * sx) : ((gx + 0.5f) * sx - 0.5f);
                        fy = std::max(0.0f, std::min(fy, static_cast<float>(n_side - 1)));
                        fx = std::max(0.0f, std::min(fx, static_cast<float>(n_side - 1)));
                        uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
                        uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
                        uint32_t y1 = std::min(y0 + 1u, n_side - 1u);
                        uint32_t x1 = std::min(x0 + 1u, n_side - 1u);
                        float wy = fy - static_cast<float>(y0);
                        float wx = fx - static_cast<float>(x0);
                        float w00 = (1.0f - wy) * (1.0f - wx);
                        float w01 = (1.0f - wy) * wx;
                        float w10 = wy * (1.0f - wx);
                        float w11 = wy * wx;
                        const float* p00 = pe_data + static_cast<size_t>(y0 * n_side + x0) * H;
                        const float* p01 = pe_data + static_cast<size_t>(y0 * n_side + x1) * H;
                        const float* p10 = pe_data + static_cast<size_t>(y1 * n_side + x0) * H;
                        const float* p11 = pe_data + static_cast<size_t>(y1 * n_side + x1) * H;
                        uint32_t h = 0;
#if defined(__aarch64__)
                        const float32x4_t vw00 = vdupq_n_f32(w00);
                        const float32x4_t vw01 = vdupq_n_f32(w01);
                        const float32x4_t vw10 = vdupq_n_f32(w10);
                        const float32x4_t vw11 = vdupq_n_f32(w11);
                        for (; h + 4 <= H; h += 4) {
                            float32x4_t acc = vmulq_f32(vld1q_f32(p00 + h), vw00);
                            acc = vmlaq_f32(acc, vld1q_f32(p01 + h), vw01);
                            acc = vmlaq_f32(acc, vld1q_f32(p10 + h), vw10);
                            acc = vmlaq_f32(acc, vld1q_f32(p11 + h), vw11);
                            vst1q_f32(tmp_row.data() + h, acc);
                        }
#endif
                        for (; h < H; ++h) {
                            tmp_row[h] = w00 * p00[h] + w01 * p01[h] + w10 * p10[h] + w11 * p11[h];
                        }
                        f32_to_bf16_range(tmp_row.data(), out_row, H);
                    }
                }
            });
            }
            if (act_mapped) {
                act_ion->flush(vplan->act_pos_res_off, pos_elems * sizeof(uint16_t));
            } else {
                act_ion->upload(pos_dst, pos_elems * sizeof(uint16_t), vplan->act_pos_res_off);
            }
        }
    } else {
        // Read pre-embedded input patches F32 -> BF16 and upload
        const size_t in_elems = static_cast<size_t>(S) * H;
        ctx.host_f32_in.resize(in_elems);
        if (!read_tensor_to_host(g.input_patches, ctx.host_f32_in.data(), in_elems * sizeof(float))) {
            return false;
        }
        if (act_mapped) {
            f32_to_bf16_vec(ctx.host_f32_in.data(),
                            reinterpret_cast<uint16_t*>(act_mapped + vplan->act_hidden_off), in_elems);
            act_ion->flush(vplan->act_hidden_off, in_elems * sizeof(uint16_t));
        } else {
            ctx.host_bf16_in.resize(in_elems);
            f32_to_bf16_vec(ctx.host_f32_in.data(), ctx.host_bf16_in.data(), in_elems);
            act_ion->upload(ctx.host_bf16_in.data(), in_elems * sizeof(uint16_t),
                            vplan->act_hidden_off);
        }
    }

    // Compute optional 2D Vision RoPE cos/sin + tail mask
    const bool any_rope = (first_attn != nullptr) && first_attn->has_rope;
    const bool split_2d_rope = (first_attn != nullptr) && first_attn->rope_split_2d;
    std::vector<int32_t> pos_y_buf;
    if (any_rope) {
        if (split_2d_rope) {
            ctx.host_pos_buf.resize(S);
            pos_y_buf.resize(S);
            if (!read_tensor_to_host(first_attn->rope.pos, ctx.host_pos_buf.data(), S * sizeof(int32_t)) ||
                !read_tensor_to_host(first_attn->rope_pos_y, pos_y_buf.data(), S * sizeof(int32_t))) {
                return false;
            }
            if (!ctx.vit_rope_table.matches(first_attn->rope, D / 2u, nullptr)) {
                build_rope_freq_table(first_attn->rope, nullptr, D / 2u, ctx.vit_rope_table);
            }
        } else {
            ctx.host_pos_buf.resize(4u * S);
            if (!read_tensor_to_host(first_attn->rope.pos, ctx.host_pos_buf.data(), 4u * S * sizeof(int32_t))) {
                return false;
            }
            if (!ctx.vit_rope_table.matches(first_attn->rope, D, nullptr)) {
                build_rope_freq_table(first_attn->rope, nullptr, D, ctx.vit_rope_table);
            }
        }
    }
    auto fill_vit_dyn = [&](uint8_t* base_buf) {
        if (any_rope) {
            auto* cos_p = reinterpret_cast<float*>(base_buf + vplan->dyn_cos_off);
            auto* sin_p = reinterpret_cast<float*>(base_buf + vplan->dyn_sin_off);
            if (split_2d_rope) {
                const uint32_t q = D / 4u;
                const uint32_t half_d = D / 2u;
                std::vector<float> cx(static_cast<size_t>(S) * q), sx(static_cast<size_t>(S) * q);
                std::vector<float> cy(static_cast<size_t>(S) * q), sy(static_cast<size_t>(S) * q);
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, ctx.host_pos_buf.data(), S, cx.data(), sx.data());
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, pos_y_buf.data(), S, cy.data(), sy.data());
                for (uint32_t s = 0; s < S; ++s) {
                    std::memcpy(cos_p + static_cast<size_t>(s) * half_d, cx.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(cos_p + static_cast<size_t>(s) * half_d + q, cy.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(sin_p + static_cast<size_t>(s) * half_d, sx.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                    std::memcpy(sin_p + static_cast<size_t>(s) * half_d + q, sy.data() + static_cast<size_t>(s) * q, q * sizeof(float));
                }
            } else {
                compute_ggml_rope_cos_sin_fast(ctx.vit_rope_table, ctx.host_pos_buf.data(), S, cos_p, sin_p);
            }
        }
        if (vrun != nullptr && !vrun->tail_masks.empty()) {
            for (const auto& tm : vrun->tail_masks) {
                auto* tmask_p = reinterpret_cast<float*>(base_buf + tm.off);
                for (uint32_t k = 0; k < tm.b_kv; ++k) {
                    tmask_p[k] = (tm.valid_tail == 0 || k < tm.valid_tail) ? 0.0f : -1e9f;
                }
            }
        } else {
            auto* tmask_p = reinterpret_cast<float*>(base_buf + vplan->dyn_tmask_off);
            const uint32_t valid_tail = S % vplan->b_kv;
            for (uint32_t k = 0; k < vplan->b_kv; ++k) {
                tmask_p[k] = (valid_tail == 0 || k < valid_tail) ? 0.0f : -1e9f;
            }
        }
    };
    const size_t dyn_bytes = vrun ? vrun->dyn_bytes : dyn_ion->size();
    if (dyn_mapped) {
        fill_vit_dyn(dyn_mapped);
        dyn_ion->flush(0, dyn_bytes);
    } else {
        ctx.host_rope_buf.assign(dyn_bytes, 0);
        fill_vit_dyn(ctx.host_rope_buf.data());
        dyn_ion->upload(ctx.host_rope_buf.data(), ctx.host_rope_buf.size(), 0);
    }
    return true;
}

ggml_status VitRequest::launch() {
    MultiFullnetRequest& req = ctx.launch_req;
    auto tp_vnpu = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (vrun != nullptr && !vrun->steps.empty()) {
        AsyncScopeGuard async_guard(*rt);
        auto resolve_src = [&](VitReusableStep::Source src) -> uint64_t {
            switch (src) {
                case VitReusableStep::Source::Weights: return wbuf->base_addr;
                case VitReusableStep::Source::HalfPack: return vit_pack.dev_addr;
                case VitReusableStep::Source::PatchWeight: return patch_w_dev_addr;
                case VitReusableStep::Source::ConvWeight: return conv_w_dev_addr;
            }
            return 0ULL;
        };
        for (const auto& step : vrun->steps) {
            req.reset_keep_capacity();
            req.inputs.push_back({act_ion->device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({dyn_ion->device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
            for (const auto& tb : step.bindings) {
                req.inputs.push_back({resolve_src(tb.source) + tb.offset,
                                      make_tagged_addr(tb.tag, 0), 0});
            }
            req.outputs.push_back({out_ion->device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
            step.program->fill_request(req);
            rt->launch_async(req);
            ctx.stats.multi_fullnet_launches++;
        }
        rt->sync_if_inflight();
        async_guard.dismiss();
    } else {
        // Launch ONE single MULTI_FULLNET for Patch-Embed + all ViT blocks + post_ln + merger!
        req.reset_keep_capacity();
        req.inputs.push_back({act_ion->device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({dyn_ion->device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        if (g.has_patch_embed) {
            req.inputs.push_back({patch_w_dev_addr, make_tagged_addr(16u, 0), 0});
        }
        if (vit_pack.dev_addr != 0) {
            req.inputs.push_back({vit_pack.dev_addr, make_tagged_addr(17u, 0), 0});
        }
        if (conv_w_dev_addr != 0) {
            req.inputs.push_back({conv_w_dev_addr, make_tagged_addr(18u, 0), 0});
        }
        req.outputs.push_back({out_ion->device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        vplan->cmd.fill_request(req);

        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }
    if (prof) ctx.prof.vit_npu_us += us_since(tp_vnpu);

    auto tp_vpost = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t out_elems = static_cast<size_t>(out_tokens) * out_dim;
    ctx.host_f32_out.resize(out_elems);
    if (g.has_merger || g.has_pool_proj) {
        const uint16_t* m_out = ctx.opt_mmap_ion ? static_cast<const uint16_t*>(out_ion->map()) : nullptr;
        if (m_out) {
            out_ion->invalidate(0, out_elems * sizeof(uint16_t));
            bf16_to_f32_vec(m_out, ctx.host_f32_out.data(), out_elems);
        } else {
            ctx.host_bf16_out.resize(out_elems);
            out_ion->download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t), 0);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
        }
    } else {
        if (act_mapped) {
            act_ion->invalidate(vplan->act_out_off, out_elems * sizeof(uint16_t));
            bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(act_mapped + vplan->act_out_off),
                            ctx.host_f32_out.data(), out_elems);
        } else {
            ctx.host_bf16_out.resize(out_elems);
            act_ion->download(ctx.host_bf16_out.data(), out_elems * sizeof(uint16_t),
                              vplan->act_out_off);
            bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_out.data(), out_elems);
        }
    }
    write_tensor_from_host(g.output_tensor, ctx.host_f32_out.data(),
                           out_elems * sizeof(float), /*keep_shadow=*/true);
    if (prof) {
        ctx.prof.vit_post_us += us_since(tp_vpost);
        ctx.prof.vit_calls++;
    }

    ctx.stats.vit_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
