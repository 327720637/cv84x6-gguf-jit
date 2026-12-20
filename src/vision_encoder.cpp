#include "cv84x6/vision_encoder.hpp"

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace cv84x6 {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

size_t uploaded_cmd_bytes(const UploadedCmdBuffer& up) {
    size_t s = 0;
    for (uint32_t c = 0; c < up.num_cores; ++c) {
        s += up.bdc[c].size() + up.gdma[c].size();
    }
    return s;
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

    // Pack all ViT static weights into a single contiguous host blob then upload to ION
    std::vector<uint8_t> blob;
    blob.reserve(mmproj_.file_size() + 16 * 1024 * 1024);

    auto append_aligned = [&](const void* src, size_t nbytes) -> uint64_t {
        size_t off = align_up_sz(blob.size(), 256u);
        blob.resize(off + nbytes, 0);
        if (nbytes > 0) std::memcpy(blob.data() + off, src, nbytes);
        return static_cast<uint64_t>(off);
    };

    auto pack_f32_tensor = [&](const std::string& name) -> uint64_t {
        const auto* t = mmproj_.find_tensor(name);
        if (!t) throw std::runtime_error("Missing mmproj tensor: " + name);
        if (t->type == GgmlType::F32) {
            return append_aligned(t->data, static_cast<size_t>(t->nbytes));
        }
        auto f = dequantize_tensor_to_f32(*t);
        return append_aligned(f.data(), f.size() * sizeof(float));
    };

    auto pack_bf16_tensor = [&](const std::string& name) -> uint64_t {
        const auto* t = mmproj_.find_tensor(name);
        if (!t) throw std::runtime_error("Missing mmproj tensor: " + name);
        if (t->type == GgmlType::BF16) {
            return append_aligned(t->data, static_cast<size_t>(t->nbytes));
        }
        auto f = dequantize_tensor_to_f32(*t);
        std::vector<uint16_t> bf(f.size());
        for (size_t i = 0; i < f.size(); ++i) bf[i] = f32_to_bf16(f[i]);
        return append_aligned(bf.data(), bf.size() * sizeof(uint16_t));
    };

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
            std::vector<uint16_t> pw_bf16;
            if (pw1_t) {
                auto pw1 = dequantize_tensor_to_f32(*pw1_t);
                pw_bf16.resize(static_cast<size_t>(H) * (2u * half_p));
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
            w_off_.patch_w = append_aligned(pw_bf16.data(), pw_bf16.size() * sizeof(uint16_t));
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
        w_off_.total_bytes = align_up_sz(blob.size(), 4096u);

        weights_ion_ = rt_->alloc_ion(static_cast<size_t>(w_off_.total_bytes));
        weights_ion_.upload(blob.data(), blob.size(), 0);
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
    plan_cmd_ = UploadedCmdBuffer{};
    plan_cmd_ion_bytes_ = 0;
}

size_t VisionEncoder::current_ion_bytes() const {
    return weights_ion_.size() + act_ion_.size() + dyn_ion_.size() +
           out_ion_.size() + plan_cmd_ion_bytes_;
}

bool VisionEncoder::ensure_plan(uint32_t grid_h, uint32_t grid_w,
                                double& out_jit_ms, bool& out_cache_hit) {
    if (cached_gh_ == grid_h && cached_gw_ == grid_w && plan_cmd_.repeat_groups > 0) {
        out_jit_ms = 0.0;
        out_cache_hit = true;
        return true;
    }
    out_cache_hit = false;
    auto t0 = Clock::now();

    // Release previous resolution's scratch & CMD buffers before allocating new ones
    release_dynamic_cache();

    const auto& vc = mmproj_.vision_config();
    const uint32_t S = grid_h * grid_w;
    const uint32_t m2 = vc.spatial_merge_size * vc.spatial_merge_size;
    const uint32_t S_merged = S / m2;

    cached_act_ = plan_vit_act_layout(grid_h, grid_w, vc);
    cached_dyn_ = plan_vit_dynamic_layout(grid_h, grid_w, vc);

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

    std::vector<MultiCoreCmdBuffer> blk_cmds;
    blk_cmds.reserve(vc.n_layers);
    std::vector<const MultiCoreCmdBuffer*> ptrs;
    ptrs.reserve(static_cast<size_t>(vc.n_layers) + 2u);
    ptrs.push_back(&stem_cmd);
    for (uint32_t l = 0; l < vc.n_layers; ++l) {
        blk_cmds.push_back(blk_tmpl);
        patch_vit_block_cmd_buffer(blk_cmds.back(), w_off_.blocks[l]);
        ptrs.push_back(&blk_cmds.back());
    }
    ptrs.push_back(&merger_cmd);

    plan_cmd_ = rt_->upload_cmd_groups(ptrs);
    plan_cmd_ion_bytes_ = uploaded_cmd_bytes(plan_cmd_);
    cached_gh_ = grid_h;
    cached_gw_ = grid_w;

    auto t1 = Clock::now();
    out_jit_ms = ms_since(t0, t1);
    return true;
}

bool VisionEncoder::encode_image(const ImageRgb& img, VisionEncodeResult& out,
                                 uint64_t min_pixels, uint64_t max_pixels,
                                 std::string* err_msg) {
    if (!loaded_ || !rt_) {
        if (err_msg) *err_msg = "VisionEncoder not loaded";
        return false;
    }

    auto t_total0 = Clock::now();
    const auto& vc = mmproj_.vision_config();

    PreprocessedImage prep;
    if (!preprocess_qwen35_image(img, vc, prep, min_pixels, max_pixels, err_msg)) {
        return false;
    }
    auto t_prep1 = Clock::now();

    double jit_ms = 0.0;
    bool cache_hit = false;
    try {
        ensure_plan(prep.grid_h, prep.grid_w, jit_ms, cache_hit);

        auto t_up0 = Clock::now();
        fill_vit_dynamic_buffer(dyn_host_buf_, cached_dyn_, prep, vc);
        dyn_ion_.upload(dyn_host_buf_.data(), dyn_host_buf_.size(), 0);
        auto t_up1 = Clock::now();

        MultiFullnetRequest req;
        req.inputs.push_back({act_ion_.device_addr(), make_tagged_addr(kTagVitAct, 0),
                              static_cast<uint32_t>(act_ion_.size())});
        req.inputs.push_back({weights_ion_.device_addr(), make_tagged_addr(kTagVitWeights, 0),
                              static_cast<uint32_t>(weights_ion_.size())});
        req.inputs.push_back({dyn_ion_.device_addr(), make_tagged_addr(kTagVitDynamic, 0),
                              static_cast<uint32_t>(dyn_ion_.size())});
        req.outputs.push_back({out_ion_.device_addr(), make_tagged_addr(kTagVitOut, 0),
                               static_cast<uint32_t>(out_ion_.size())});
        plan_cmd_.fill_request(req);

        auto t_npu0 = Clock::now();
        rt_->launch_sync(req);
        auto t_npu1 = Clock::now();

        out = VisionEncodeResult{};
        out.grid_t = prep.grid_t;
        out.grid_h = prep.grid_h;
        out.grid_w = prep.grid_w;
        out.num_vis_tokens = prep.num_vis_tokens;
        out.out_dim = vc.projection_dim;
        out.embeds_bf16.resize(static_cast<size_t>(out.num_vis_tokens) * out.out_dim);
        out_ion_.download(out.embeds_bf16.data(), out.embeds_bf16.size() * sizeof(uint16_t), 0);
        auto t_dl1 = Clock::now();

        out.stats.orig_w = img.width;
        out.stats.orig_h = img.height;
        out.stats.grid_h = prep.grid_h;
        out.stats.grid_w = prep.grid_w;
        out.stats.num_patches = prep.num_patches;
        out.stats.num_vis_tokens = prep.num_vis_tokens;
        out.stats.plan_cache_hit = cache_hit;
        out.stats.preprocess_ms = ms_since(t_total0, t_prep1);
        out.stats.jit_ms = jit_ms;
        out.stats.upload_ms = ms_since(t_up0, t_up1);
        out.stats.npu_ms = ms_since(t_npu0, t_npu1);
        out.stats.download_ms = ms_since(t_npu1, t_dl1);
        out.stats.total_ms = ms_since(t_total0, t_dl1);
        out.stats.act_ion_bytes = act_ion_.size();
        out.stats.dyn_ion_bytes = dyn_ion_.size();
        out.stats.cmd_ion_bytes = plan_cmd_ion_bytes_;
        out.stats.out_ion_bytes = out_ion_.size();
        out.stats.total_ion_bytes = current_ion_bytes();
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
