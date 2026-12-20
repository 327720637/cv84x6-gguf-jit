#include "cv84x6/vision_encoder.hpp"

#include <array>
#include <chrono>
#include "static_program.hpp"
#include "vision_device.hpp"
#include "half_pair.hpp"
#include <cstring>
#include <stdexcept>

namespace cv84x6 {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

detail::WorkerPool& vision_workers() {
    static detail::WorkerPool pool;
    return pool;
}

} // namespace

bool VisionEncoder::load(const std::string& mmproj_path, BareRuntime& rt, std::string* err_msg) {
    auto t0 = Clock::now();
    release_dynamic_cache();
    weights_ion_.release();
    loaded_ = false;
    rt_ = &rt;

    if (!mmproj_.open(mmproj_path, err_msg)) {
        return false;
    }
    const auto& vc = mmproj_.vision_config();
    if (!vc.has_vision_encoder || vc.n_layers == 0 || vc.hidden_size == 0 || vc.ffn_size == 0 ||
        vc.n_heads == 0 || vc.projection_dim == 0) {
        if (err_msg) *err_msg = "Invalid or incomplete vision metadata in mmproj GGUF: " + mmproj_path;
        return false;
    }
    auto t1 = Clock::now();
    load_stats_.parse_ms = ms_since(t0, t1);

    // Compute offsets before allocating ION. The GGUF stays mapped throughout
    // load, so native weights can go directly to their final address.
    struct Transfer {
        const GgufTensorInfo* tensor;
        size_t offset, bytes;
        bool bf16;
    };
    size_t cursor = 0;
    std::vector<Transfer> transfers;
    std::vector<uint16_t> pw_bf16;
    auto reserve = [&](const GgufTensorInfo* t, size_t n, bool bf16) {
        const size_t off = align_up_sz(cursor, 256u);
        const size_t width = bf16 ? 2 : 4;
        if (n == 0 || n > (SIZE_MAX - 4095 - off) / width)
            throw std::runtime_error("Invalid mmproj tensor size");
        transfers.push_back({t, off, n * width, bf16});
        cursor = off + n * width;
        return uint64_t(off);
    };
    auto pack_tensor = [&](const std::string& name, bool bf16) {
        const auto* t = mmproj_.find_tensor(name);
        if (!t) throw std::runtime_error("Missing mmproj tensor: " + name);
        size_t n = 1;
        for (uint64_t d : t->shape) {
            if (d == 0 || d > SIZE_MAX / n) throw std::runtime_error("Invalid shape: " + name);
            n *= d;
        }
        return reserve(t, n, bf16);
    };
    auto pack_f32_tensor = [&](const std::string& name) { return pack_tensor(name, false); };
    auto pack_bf16_tensor = [&](const std::string& name) { return pack_tensor(name, true); };

    try {
        w_off_ = VitWeightOffsets{};

        // 1. Patch Embedding: concat [v.patch_embd.weight (t=0), v.patch_embd.weight.1 (t=1)] -> [H, 1536] BF16
        {
            const auto* pw0_t = mmproj_.find_tensor("v.patch_embd.weight");
            const auto* pw1_t = mmproj_.find_tensor("v.patch_embd.weight.1");
            if (!pw0_t) throw std::runtime_error("Missing v.patch_embd.weight");
            auto pw0 = dequantize_tensor_to_f32(*pw0_t);
            const uint32_t H = vc.hidden_size;
            const uint32_t half_p = static_cast<uint32_t>(pw0.size() / H);
            if (!half_p || pw0.size() != size_t(half_p) * H)
                throw std::runtime_error("Invalid patch projection dimensions");
            if (pw1_t) {
                auto pw1 = dequantize_tensor_to_f32(*pw1_t);
                if (pw1.size() != pw0.size()) throw std::runtime_error("Inconsistent patch frame dimensions");
                pw_bf16.resize(pw0.size() * 2);
                for (uint32_t o = 0; o < H; ++o) {
                    uint16_t* dst = pw_bf16.data() + static_cast<size_t>(o) * (2u * half_p);
                    const float* s0 = pw0.data() + static_cast<size_t>(o) * half_p;
                    const float* s1 = pw1.data() + static_cast<size_t>(o) * half_p;
                    for (uint32_t k = 0; k < half_p; ++k) dst[k] = f32_to_bf16(s0[k]);
                    for (uint32_t k = 0; k < half_p; ++k) dst[half_p + k] = f32_to_bf16(s1[k]);
                }
            } else {
                pw_bf16.resize(pw0.size());
                for (size_t i = 0; i < pw0.size(); ++i) pw_bf16[i] = f32_to_bf16(pw0[i]);
            }
            w_off_.patch_w = reserve(nullptr, pw_bf16.size(), true);
            w_off_.patch_b = pack_f32_tensor("v.patch_embd.bias");
        }

        // 2. 2D Learned Position Embedding [2304, H] BF16
        w_off_.pos_emb_w = pack_bf16_tensor("v.position_embd.weight");

        // 3. 24 ViT Transformer Blocks
        w_off_.blocks.resize(vc.n_layers);
        for (uint32_t l = 0; l < vc.n_layers; ++l) {
            std::string pfx = "v.blk." + std::to_string(l) + ".";
            auto& b = w_off_.blocks[l];
            b.ln1_w = pack_f32_tensor(pfx + "ln1.weight");
            b.ln1_b = pack_f32_tensor(pfx + "ln1.bias");
            b.qkv_w = pack_bf16_tensor(pfx + "attn_qkv.weight");
            b.qkv_b = pack_f32_tensor(pfx + "attn_qkv.bias");
            b.out_w = pack_bf16_tensor(pfx + "attn_out.weight");
            b.out_b = pack_f32_tensor(pfx + "attn_out.bias");
            b.ln2_w = pack_f32_tensor(pfx + "ln2.weight");
            b.ln2_b = pack_f32_tensor(pfx + "ln2.bias");
            b.up_w = pack_bf16_tensor(pfx + "ffn_up.weight");
            b.up_b = pack_f32_tensor(pfx + "ffn_up.bias");
            b.down_w = pack_bf16_tensor(pfx + "ffn_down.weight");
            b.down_b = pack_f32_tensor(pfx + "ffn_down.bias");
        }

        // 4. Post-LN + 2x2 Spatial Merger
        w_off_.post_ln_w = pack_f32_tensor("v.post_ln.weight");
        w_off_.post_ln_b = pack_f32_tensor("v.post_ln.bias");
        w_off_.mm0_w = pack_bf16_tensor("mm.0.weight");
        w_off_.mm0_b = pack_f32_tensor("mm.0.bias");
        w_off_.mm2_w = pack_bf16_tensor("mm.2.weight");
        w_off_.mm2_b = pack_f32_tensor("mm.2.bias");
        w_off_.total_bytes = align_up_sz(cursor, 4096u);

        weights_ion_ = rt_->alloc_ion(static_cast<size_t>(w_off_.total_bytes));
        auto* base = static_cast<uint8_t*>(weights_ion_.map());
        auto copy = [&](size_t begin, size_t end) {
            std::vector<uint16_t> staging;
            for (size_t i = begin; i < end; ++i) {
                const auto& job = transfers[i];
                const auto* t = job.tensor;
                if (!t) {
                    weights_ion_.upload(pw_bf16.data(), job.bytes, job.offset);
                } else if (t->type == (job.bf16 ? GgmlType::BF16 : GgmlType::F32)) {
                    if (job.bytes != t->nbytes) throw std::runtime_error("Invalid mmproj storage");
                    weights_ion_.upload(t->data, job.bytes, job.offset);
                } else if (!job.bf16) {
                    const auto f = dequantize_tensor_to_f32(*t);
                    weights_ion_.upload(f.data(), job.bytes, job.offset);
                } else {
                    const size_t n = job.bytes / 2;
                    if (!base) staging.resize(n);
                    auto* dst = base ? reinterpret_cast<uint16_t*>(base + job.offset) : staging.data();
                    if (t->type == GgmlType::F16 && uintptr_t(t->data) % 2 == 0) {
                        if (job.bytes != t->nbytes) throw std::runtime_error("Invalid F16 storage");
                        detail::round_half_weights(reinterpret_cast<const uint16_t*>(t->data), dst, n);
                    } else {
                        const auto f = dequantize_tensor_to_f32(*t);
                        for (size_t j = 0; j < n; ++j) dst[j] = f32_to_bf16(f[j]);
                    }
                    if (base) weights_ion_.flush(job.offset, job.bytes);
                    else weights_ion_.upload(dst, job.bytes, job.offset);
                }
            }
        };
        if (base) vision_workers().parallel_for(transfers.size(), 1, copy);
        else copy(0, transfers.size());
    } catch (const std::exception& e) {
        if (err_msg) *err_msg = e.what();
        weights_ion_.release();
        return false;
    }

    auto t2 = Clock::now();
    load_stats_.pack_upload_ms = ms_since(t1, t2);
    load_stats_.total_ms = ms_since(t0, t2);
    load_stats_.static_weights_ion_bytes = weights_ion_.size();
    loaded_ = true;
    return true;
}

void VisionEncoder::release_dynamic_cache() {
    cached_gh_ = 0;
    cached_gw_ = 0;
    act_ion_.release();
    dyn_ion_.release();
    out_ion_.release();
    plan_cmd_ = {};
    plan_storage_.release();
}

size_t VisionEncoder::current_ion_bytes() const {
    return weights_ion_.size() + act_ion_.size() + dyn_ion_.size() +
           out_ion_.size() + plan_storage_.size();
}

bool VisionEncoder::ensure_plan(uint32_t grid_h, uint32_t grid_w, uint32_t images,
                                double& out_jit_ms, bool& out_cache_hit) {
    if (cached_gh_ == grid_h && cached_gw_ == grid_w &&
        cached_act_.images == images && plan_storage_.size()) {
        out_jit_ms = 0.0;
        out_cache_hit = true;
        return true;
    }
    out_cache_hit = false;
    auto t0 = Clock::now();

    // Release previous resolution's scratch & CMD buffers before allocating new ones
    release_dynamic_cache();

    const auto& vc = mmproj_.vision_config();
    const uint32_t S = grid_h * grid_w * images;
    const uint32_t m2 = vc.spatial_merge_size * vc.spatial_merge_size;
    const uint32_t S_merged = S / m2;

    cached_act_ = plan_vit_act_layout(grid_h, grid_w, vc, images);
    cached_dyn_ = plan_vit_dynamic_layout(grid_h, grid_w, vc, images);

    act_ion_ = rt_->alloc_ion(static_cast<size_t>(cached_act_.total_bytes));
    dyn_ion_ = rt_->alloc_ion(static_cast<size_t>(cached_dyn_.total_bytes));
    out_ion_ = rt_->alloc_ion(static_cast<size_t>(S_merged) * vc.projection_dim * 2u);

    // Build 1-launch 26-group command buffer:
    //   group 0:      Stem (PatchEmbed + 4-core NPU 2D Bilinear PosEmbed)
    //   groups 1..24: 24 ViT blocks cloned & patched from ONE single template!
    //   group 25:     Post-LN + 2x2 Spatial Merger (mm.0 + GELU + mm.2)
    const uint32_t nc = rt_->num_cores();
    const uint32_t cs = rt_->core_start();
    MultiCoreCmdBuffer stem_cmd = jit_vit_stem_4core(grid_h, grid_w, vc, cached_act_, cached_dyn_, w_off_, nc, cs);
    MultiCoreCmdBuffer blk_tmpl = jit_vit_block_4core(S, vc, cached_act_, cached_dyn_, {}, nc, cs);
    MultiCoreCmdBuffer merger_cmd = jit_vit_merger_4core(S, vc, cached_act_, w_off_, /*merger_use_erf_gelu=*/true, nc, cs);

    // All layers reference one immutable block. Bind the final ION streams
    // as they are copied, without cloning the whole network in ARM memory.
    std::vector<const MultiCoreCmdBuffer*> groups(size_t(vc.n_layers) + 2u, &blk_tmpl);
    groups.front() = &stem_cmd;
    groups.back() = &merger_cmd;
    auto program = detail::StaticProgram::upload_groups(*rt_, groups, true, vision_workers(),
        [&](size_t i, const CoreCmdStream& core, uint8_t* dst) {
            if (i && i <= vc.n_layers) detail::bind_vision_block(core, dst, w_off_.blocks[i - 1]);
        });
    plan_storage_ = std::move(program.storage);
    plan_cmd_ = std::move(program.request);
    dyn_ion_.map();
    out_ion_.map();
    cached_gh_ = grid_h;
    cached_gw_ = grid_w;

    auto t1 = Clock::now();
    out_jit_ms = ms_since(t0, t1);
    return true;
}

bool VisionEncoder::encode_image(const ImageRgb& img, VisionEncodeResult& out,
                                 uint64_t min_pixels, uint64_t max_pixels,
                                 std::string* err_msg) {
    return encode_impl(&img, 1, &out, min_pixels, max_pixels, err_msg);
}

bool VisionEncoder::encode_batch(const std::vector<ImageRgb>& images, std::vector<VisionEncodeResult>& out,
                                 uint64_t min_pixels, uint64_t max_pixels, std::string* err_msg) {
    if (images.empty() || images.size() > kMaxVisionImages) {
        if (err_msg) *err_msg = "Invalid image batch size";
        return false;
    }
    std::vector<VisionEncodeResult> results(images.size());
    if (!encode_impl(images.data(), static_cast<uint32_t>(images.size()), results.data(),
                     min_pixels, max_pixels, err_msg)) return false;
    out = std::move(results);
    return true;
}

bool VisionEncoder::encode_impl(const ImageRgb* images, uint32_t count, VisionEncodeResult* outputs,
                                uint64_t min_pixels, uint64_t max_pixels, std::string* err_msg) {
    if (!loaded_ || !rt_) {
        if (err_msg) *err_msg = "VisionEncoder not loaded";
        return false;
    }
    const auto t_total0 = Clock::now();
    const auto& vc = mmproj_.vision_config();
    try {
        std::array<PreprocessedImage, kMaxVisionImages> items;
        auto prepare = [&](uint32_t i) {
            std::string error;
            if (!detail::prepare_vision_input(images[i], vc, items[i], min_pixels, max_pixels, &error))
                throw std::invalid_argument(error);
        };
        if (count > 1) {
            // Reject an over-budget or heterogeneous batch before materializing the pixel arrays.
            const uint32_t p = vc.patch_size ? vc.patch_size : 16u;
            if (vc.spatial_merge_size != 2) throw std::invalid_argument("expected 2x2 image merge");
            uint32_t h = 0, w = 0;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t rh = 0, rw = 0;
                if (!smart_resize(images[i].height, images[i].width, min_pixels, max_pixels,
                                  p * 2, rh, rw, err_msg)) return false;
                if (i && (rh != h || rw != w)) throw std::invalid_argument("vision batch requires equal grids");
                h = rh;
                w = rw;
            }
            plan_vit_act_layout(h / p, w / p, vc, count);
        }
        vision_workers().run_ncore(count, prepare);

        const auto& prep = items.front();
        const auto t_prep1 = Clock::now();
        double jit_ms = 0.0;
        bool cache_hit = false;
        ensure_plan(prep.grid_h, prep.grid_w, count, jit_ms, cache_hit);

        auto t_up0 = Clock::now();
        if (auto* dst = static_cast<uint8_t*>(dyn_ion_.map())) {
            detail::write_vision_inputs(dst, dyn_ion_.size(), cached_dyn_, items.data(), count, vc);
            dyn_ion_.flush(0, cached_dyn_.total_bytes);
        } else {
            fill_vit_dynamic_batch(dyn_host_buf_, cached_dyn_, items.data(), count, vc);
            dyn_ion_.upload(dyn_host_buf_.data(), dyn_host_buf_.size(), 0);
        }
        auto t_up1 = Clock::now();

        MultiFullnetRequest req = plan_cmd_;
        req.inputs.push_back({act_ion_.device_addr(), make_tagged_addr(kTagVitAct, 0),
                              static_cast<uint32_t>(act_ion_.size())});
        req.inputs.push_back({weights_ion_.device_addr(), make_tagged_addr(kTagVitWeights, 0),
                              static_cast<uint32_t>(weights_ion_.size())});
        req.inputs.push_back({dyn_ion_.device_addr(), make_tagged_addr(kTagVitDynamic, 0),
                              static_cast<uint32_t>(dyn_ion_.size())});
        req.outputs.push_back({out_ion_.device_addr(), make_tagged_addr(kTagVitOut, 0),
                               static_cast<uint32_t>(out_ion_.size())});

        auto t_npu0 = Clock::now();
        rt_->launch_sync(req);
        auto t_npu1 = Clock::now();

        const size_t values = static_cast<size_t>(prep.num_vis_tokens) * vc.projection_dim;
        for (uint32_t i = 0; i < count; ++i) {
            auto& out = outputs[i];
            out = VisionEncodeResult{};
            out.grid_t = prep.grid_t;
            out.grid_h = prep.grid_h;
            out.grid_w = prep.grid_w;
            out.num_vis_tokens = prep.num_vis_tokens;
            out.out_dim = vc.projection_dim;
            out.embeds_bf16.resize(values);
            out_ion_.download(out.embeds_bf16.data(), values * sizeof(uint16_t), i * values * sizeof(uint16_t));
        }
        const auto t_dl1 = Clock::now();
        for (uint32_t i = 0; i < count; ++i) {
            auto& out = outputs[i];
            const auto& img = images[i];
            out.stats.batch_size = count;
            out.stats.orig_w = img.width;
            out.stats.orig_h = img.height;
            out.stats.grid_h = prep.grid_h;
            out.stats.grid_w = prep.grid_w;
            out.stats.num_patches = prep.num_patches;
            out.stats.num_vis_tokens = prep.num_vis_tokens;
            out.stats.plan_cache_hit = cache_hit;
            out.stats.preprocess_ms = ms_since(t_total0, t_prep1) / count;
            out.stats.jit_ms = jit_ms / count;
            out.stats.upload_ms = ms_since(t_up0, t_up1) / count;
            out.stats.npu_ms = ms_since(t_npu0, t_npu1) / count;
            out.stats.download_ms = ms_since(t_npu1, t_dl1) / count;
            out.stats.total_ms = ms_since(t_total0, t_dl1) / count;
            out.stats.act_ion_bytes = act_ion_.size();
            out.stats.dyn_ion_bytes = dyn_ion_.size();
            out.stats.cmd_ion_bytes = plan_storage_.size();
            out.stats.out_ion_bytes = out_ion_.size();
            out.stats.total_ion_bytes = current_ion_bytes();
        }
    } catch (const std::exception& e) {
        if (err_msg) *err_msg = e.what();
        return false;
    }
    return true;
}

bool VisionEncoder::encode_image_file(const std::string& path, VisionEncodeResult& out,
                                      uint64_t min_pixels, uint64_t max_pixels,
                                      std::string* err_msg) {
    ImageRgb img;
    if (!load_image_rgb(path, img, err_msg)) {
        return false;
    }
    return encode_image(img, out, min_pixels, max_pixels, err_msg);
}

} // namespace cv84x6
