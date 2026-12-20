#include "cv84x6/vision.hpp"
#include "vision_device.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "cv84x6/third_party/stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace cv84x6 {

namespace {

inline int64_t round_by_factor(int64_t n, int64_t f) {
    // Banker's rounding (FE_TONEAREST == Python round())
    double q = static_cast<double>(n) / static_cast<double>(f);
    return static_cast<int64_t>(std::nearbyint(q)) * f;
}

inline int64_t floor_by_factor(int64_t n, int64_t f) {
    return static_cast<int64_t>(std::floor(static_cast<double>(n) / static_cast<double>(f))) * f;
}

inline int64_t ceil_by_factor(int64_t n, int64_t f) {
    return static_cast<int64_t>(std::ceil(static_cast<double>(n) / static_cast<double>(f))) * f;
}

// Pillow Catmull-Rom bicubic filter (a = -0.5)
inline double pil_bicubic_filter(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

struct ResampleCoeffs {
    int ksize = 0;
    std::vector<int> bounds;    // [dst_len * 2]: (xmin, count)
    std::vector<double> coeffs; // [dst_len * ksize]
};

ResampleCoeffs build_pil_bicubic_coeffs(int in_size, int out_size) {
    ResampleCoeffs rc;
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filterscale = std::max(1.0, scale);
    const double support = 2.0 * filterscale;
    const double inv_fs = 1.0 / filterscale;
    rc.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    rc.bounds.resize(static_cast<size_t>(out_size) * 2);
    rc.coeffs.assign(static_cast<size_t>(out_size) * static_cast<size_t>(rc.ksize), 0.0);

    for (int i = 0; i < out_size; ++i) {
        double center = (static_cast<double>(i) + 0.5) * scale;
        int xmin = std::max(0, static_cast<int>(center - support + 0.5));
        int xmax = std::min(in_size, static_cast<int>(center + support + 0.5));
        int count = xmax - xmin;
        double sum = 0.0;
        double* k = rc.coeffs.data() + static_cast<size_t>(i) * static_cast<size_t>(rc.ksize);
        for (int x = 0; x < count; ++x) {
            double w = pil_bicubic_filter((static_cast<double>(x + xmin) - center + 0.5) * inv_fs);
            k[x] = w;
            sum += w;
        }
        if (sum != 0.0) {
            for (int x = 0; x < count; ++x) k[x] /= sum;
        }
        rc.bounds[static_cast<size_t>(i) * 2 + 0] = xmin;
        rc.bounds[static_cast<size_t>(i) * 2 + 1] = count;
    }
    return rc;
}

inline uint8_t clamp_u8_round(double v) {
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return static_cast<uint8_t>(v + 0.5);
}

inline float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float gelu_erf_f32(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
}

} // namespace

bool decode_image_rgb_memory(const uint8_t* data, size_t size, ImageRgb& out,
                             std::string* err_msg) {
    if (!data || size == 0) {
        if (err_msg) *err_msg = "Empty image buffer";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    unsigned char* pixels = stbi_load_from_memory(
        data, static_cast<int>(size), &w, &h, &comp, /*desired_channels=*/3);
    if (!pixels || w <= 0 || h <= 0) {
        if (err_msg) {
            const char* reason = stbi_failure_reason();
            *err_msg = std::string("Image decode failed: ") + (reason ? reason : "unknown");
        }
        if (pixels) stbi_image_free(pixels);
        return false;
    }
    out.width = static_cast<uint32_t>(w);
    out.height = static_cast<uint32_t>(h);
    out.rgb.assign(pixels, pixels + static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    stbi_image_free(pixels);
    return true;
}

bool load_image_rgb(const std::string& path, ImageRgb& out, std::string* err_msg) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err_msg) *err_msg = "Failed to open image file: " + path;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        if (err_msg) *err_msg = "Empty image file: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        if (err_msg) *err_msg = "Failed to read image file: " + path;
        return false;
    }
    return decode_image_rgb_memory(bytes.data(), bytes.size(), out, err_msg);
}

bool smart_resize(uint32_t height, uint32_t width,
                  uint64_t min_pixels, uint64_t max_pixels,
                  uint32_t factor, uint32_t& out_h, uint32_t& out_w,
                  std::string* err_msg) {
    if (height == 0 || width == 0 || factor == 0) {
        if (err_msg) *err_msg = "smart_resize: non-positive dimensions";
        return false;
    }
    if (max_pixels < min_pixels) {
        if (err_msg) *err_msg = "smart_resize: max_pixels < min_pixels";
        return false;
    }
    uint32_t big = std::max(height, width);
    uint32_t small = std::min(height, width);
    if (static_cast<double>(big) / static_cast<double>(small) > 200.0) {
        if (err_msg) *err_msg = "smart_resize: aspect ratio > 200";
        return false;
    }
    int64_t f = static_cast<int64_t>(factor);
    int64_t h_bar = std::max<int64_t>(f, round_by_factor(static_cast<int64_t>(height), f));
    int64_t w_bar = std::max<int64_t>(f, round_by_factor(static_cast<int64_t>(width), f));
    if (static_cast<uint64_t>(h_bar) * static_cast<uint64_t>(w_bar) > max_pixels) {
        double beta = std::sqrt(static_cast<double>(height) * static_cast<double>(width) /
                                static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(f, floor_by_factor(static_cast<int64_t>(height / beta), f));
        w_bar = std::max<int64_t>(f, floor_by_factor(static_cast<int64_t>(width / beta), f));
    } else if (static_cast<uint64_t>(h_bar) * static_cast<uint64_t>(w_bar) < min_pixels) {
        double beta = std::sqrt(static_cast<double>(min_pixels) /
                                (static_cast<double>(height) * static_cast<double>(width)));
        h_bar = ceil_by_factor(static_cast<int64_t>(height * beta), f);
        w_bar = ceil_by_factor(static_cast<int64_t>(width * beta), f);
    }
    out_h = static_cast<uint32_t>(h_bar);
    out_w = static_cast<uint32_t>(w_bar);
    return true;
}

void pil_resize_bicubic(const uint8_t* src, uint32_t src_w, uint32_t src_h,
                        uint8_t* dst, uint32_t dst_w, uint32_t dst_h) {
    if (src_w == dst_w && src_h == dst_h) {
        std::memcpy(dst, src, static_cast<size_t>(src_w) * src_h * 3u);
        return;
    }

    // Horizontal pass: [src_h, src_w, 3] -> tmp [src_h, dst_w, 3] (uint8 clamp matching Pillow ImagingResample)
    ResampleCoeffs hx = build_pil_bicubic_coeffs(static_cast<int>(src_w), static_cast<int>(dst_w));
    std::vector<uint8_t> tmp(static_cast<size_t>(src_h) * dst_w * 3u, 0);
    for (uint32_t y = 0; y < src_h; ++y) {
        const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3u;
        uint8_t* trow = tmp.data() + static_cast<size_t>(y) * dst_w * 3u;
        for (uint32_t x = 0; x < dst_w; ++x) {
            int xmin = hx.bounds[static_cast<size_t>(x) * 2 + 0];
            int cnt = hx.bounds[static_cast<size_t>(x) * 2 + 1];
            const double* k = hx.coeffs.data() + static_cast<size_t>(x) * static_cast<size_t>(hx.ksize);
            double r = 0.0, g = 0.0, b = 0.0;
            for (int j = 0; j < cnt; ++j) {
                const uint8_t* px = srow + static_cast<size_t>(xmin + j) * 3u;
                double w = k[j];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
            }
            trow[static_cast<size_t>(x) * 3u + 0] = clamp_u8_round(r);
            trow[static_cast<size_t>(x) * 3u + 1] = clamp_u8_round(g);
            trow[static_cast<size_t>(x) * 3u + 2] = clamp_u8_round(b);
        }
    }

    // Vertical pass: tmp [src_h, dst_w, 3] -> dst [dst_h, dst_w, 3]
    ResampleCoeffs vy = build_pil_bicubic_coeffs(static_cast<int>(src_h), static_cast<int>(dst_h));
    for (uint32_t y = 0; y < dst_h; ++y) {
        int ymin = vy.bounds[static_cast<size_t>(y) * 2 + 0];
        int cnt = vy.bounds[static_cast<size_t>(y) * 2 + 1];
        const double* k = vy.coeffs.data() + static_cast<size_t>(y) * static_cast<size_t>(vy.ksize);
        uint8_t* drow = dst + static_cast<size_t>(y) * dst_w * 3u;
        for (uint32_t x = 0; x < dst_w; ++x) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (int j = 0; j < cnt; ++j) {
                const uint8_t* px = tmp.data() + (static_cast<size_t>(ymin + j) * dst_w + x) * 3u;
                double w = k[j];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
            }
            drow[static_cast<size_t>(x) * 3u + 0] = clamp_u8_round(r);
            drow[static_cast<size_t>(x) * 3u + 1] = clamp_u8_round(g);
            drow[static_cast<size_t>(x) * 3u + 2] = clamp_u8_round(b);
        }
    }
}

template<bool keep_f32>
static bool preprocess_image(const ImageRgb& img,
                             const VisionConfig& vcfg,
                             PreprocessedImage& out,
                             uint64_t min_pixels,
                             uint64_t max_pixels,
                             std::string* err_msg) {
    const uint32_t p = vcfg.patch_size ? vcfg.patch_size : 16u;
    const uint32_t m = vcfg.spatial_merge_size ? vcfg.spatial_merge_size : 2u;
    const uint32_t tc = vcfg.temporal_patch_size ? vcfg.temporal_patch_size : 2u;
    const uint32_t factor = p * m;

    if (!img.width || !img.height || uint64_t(img.width) * img.height > img.rgb.size() / 3u) {
        if (err_msg) *err_msg = "Invalid RGB dimensions or short pixel buffer";
        return false;
    }
    uint32_t rh = 0, rw = 0;
    if (!smart_resize(img.height, img.width, min_pixels, max_pixels, factor, rh, rw, err_msg)) {
        return false;
    }

    std::vector<uint8_t> resized;
    const auto* pixels = img.rgb.data();
    if (rw != img.width || rh != img.height) {
        resized.resize(static_cast<size_t>(rh) * rw * 3u);
        pil_resize_bicubic(img.rgb.data(), img.width, img.height, resized.data(), rw, rh);
        pixels = resized.data();
    }

    const uint32_t gh = rh / p;
    const uint32_t gw = rw / p;
    const uint32_t S = gh * gw;
    const uint32_t frame_elems = 3u * p * p;
    const uint32_t patch_dim = tc * frame_elems;

    out = PreprocessedImage{};
    out.grid_t = 1;
    out.grid_h = gh;
    out.grid_w = gw;
    out.num_patches = S;
    out.num_vis_tokens = S / (m * m);
    out.patch_dim = patch_dim;
    if constexpr (keep_f32) out.pixels_f32.resize(static_cast<size_t>(S) * patch_dim);
    out.pixels_bf16.resize(static_cast<size_t>(S) * patch_dim);

    // Keep the scalar conversion and rounding sequence, but normalize
    // each of the 256 possible channel values just once per image.
    float table[3][256];
    uint16_t table_bf[3][256];
    for (uint32_t c = 0; c < 3; ++c) {
        const float inv_std = 1.0f / vcfg.image_std[c];
        for (uint32_t x = 0; x < 256; ++x) {
            const float scaled = static_cast<float>(double(x) * (1.0 / 255.0));
            table[c][x] = (scaled - vcfg.image_mean[c]) * inv_std;
            table_bf[c][x] = f32_to_bf16(table[c][x]);
        }
    }

    // Pack patches in 2x2 spatial merge-block order (i_blk, j_blk, i2, j2).
    // Each patch row stores [t=0: (C, pH, pW), t=1: (C, pH, pW)] matching
    // concatenated [v.patch_embd.weight, v.patch_embd.weight.1]!
    size_t row_idx = 0;
    for (uint32_t i_blk = 0; i_blk < gh / m; ++i_blk) {
        for (uint32_t j_blk = 0; j_blk < gw / m; ++j_blk) {
            for (uint32_t i2 = 0; i2 < m; ++i2) {
                for (uint32_t j2 = 0; j2 < m; ++j2) {
                    const uint32_t y0 = (i_blk * m + i2) * p;
                    const uint32_t x0 = (j_blk * m + j2) * p;
                    float* dst_f = keep_f32 ? out.pixels_f32.data() + row_idx * patch_dim : nullptr;
                    uint16_t* dst_b = out.pixels_bf16.data() + row_idx * patch_dim;

                    size_t k = 0;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        for (uint32_t py = 0; py < p; ++py) {
                            const uint8_t* srow = pixels +
                                                  (static_cast<size_t>(y0 + py) * rw + x0) * 3u;
                            for (uint32_t px = 0; px < p; ++px) {
                                const uint8_t x = srow[px * 3u + c];
                                if constexpr (keep_f32) dst_f[k] = table[c][x];
                                dst_b[k] = table_bf[c][x];
                                ++k;
                            }
                        }
                    }
                    // Repeat frame 0 for temporal slices t = 1..tc-1 (still image)
                    for (uint32_t ti = 1; ti < tc; ++ti) {
                        if constexpr (keep_f32) std::memcpy(dst_f + ti * frame_elems, dst_f, frame_elems * sizeof(float));
                        std::memcpy(dst_b + ti * frame_elems, dst_b, frame_elems * sizeof(uint16_t));
                    }
                    ++row_idx;
                }
            }
        }
    }

    // 2D Vision RoPE tables [S, head_dim/2] FP32 (theta = 10000.0)
    const uint32_t D = vcfg.head_dim ? vcfg.head_dim : 64u;
    const uint32_t half_D = D / 2u;   // 32
    const uint32_t quarter_D = D / 4u;// 16
    std::vector<double> inv_freq(quarter_D);
    for (uint32_t i = 0; i < quarter_D; ++i) {
        inv_freq[i] = 1.0 / std::pow(10000.0, static_cast<double>(2u * i) / static_cast<double>(half_D));
    }

    // Use each position on each axis many times, but evaluate sin/cos once.
    const uint32_t side_max = std::max(gh, gw);
    std::vector<float> cs(size_t(side_max) * quarter_D), sn(cs.size());
    for (uint32_t t = 0; t < side_max; ++t) {
        for (uint32_t i = 0; i < quarter_D; ++i) {
            const double a = static_cast<double>(t) * inv_freq[i];
            cs[size_t(t) * quarter_D + i] = static_cast<float>(std::cos(a));
            sn[size_t(t) * quarter_D + i] = static_cast<float>(std::sin(a));
        }
    }
    out.rope_cos.resize(static_cast<size_t>(S) * half_D);
    out.rope_sin.resize(static_cast<size_t>(S) * half_D);
    row_idx = 0;
    for (uint32_t i_blk = 0; i_blk < gh / m; ++i_blk) {
        for (uint32_t j_blk = 0; j_blk < gw / m; ++j_blk) {
            for (uint32_t i2 = 0; i2 < m; ++i2) {
                for (uint32_t j2 = 0; j2 < m; ++j2) {
                    const auto y = size_t(i_blk * m + i2) * quarter_D;
                    const auto x = size_t(j_blk * m + j2) * quarter_D;
                    float* cp = out.rope_cos.data() + row_idx * half_D;
                    float* sp = out.rope_sin.data() + row_idx * half_D;
                    std::copy_n(cs.data() + y, quarter_D, cp);
                    std::copy_n(cs.data() + x, quarter_D, cp + quarter_D);
                    std::copy_n(sn.data() + y, quarter_D, sp);
                    std::copy_n(sn.data() + x, quarter_D, sp + quarter_D);
                    ++row_idx;
                }
            }
        }
    }

    // Separable 2D bilinear weights B_h [gh, side], B_w_even/odd [gw/2, side] BF16
    const uint32_t npos = vcfg.num_position_embeddings ? vcfg.num_position_embeddings : 2304u;
    const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(npos))));
    out.pos_grid_side = side;

    auto linspace_f32 = [](uint32_t n, double end) {
        std::vector<float> v(n);
        if (n == 1) {
            v[0] = 0.0f;
            return v;
        }
        double step = end / static_cast<double>(n - 1);
        for (uint32_t i = 0; i < n; ++i) {
            v[i] = static_cast<float>(step * static_cast<double>(i));
        }
        v[n - 1] = static_cast<float>(end);
        return v;
    };

    auto h_idxs = linspace_f32(gh, static_cast<double>(side - 1));
    auto w_idxs = linspace_f32(gw, static_cast<double>(side - 1));

    out.bh_bf16.assign(static_cast<size_t>(gh) * side, 0);
    for (uint32_t i = 0; i < gh; ++i) {
        uint32_t f = static_cast<uint32_t>(h_idxs[i]);
        uint32_t c = std::min(f + 1u, side - 1u);
        float d = h_idxs[i] - static_cast<float>(f);
        if (f == c) {
            out.bh_bf16[static_cast<size_t>(i) * side + f] = f32_to_bf16(1.0f);
        } else {
            out.bh_bf16[static_cast<size_t>(i) * side + f] = f32_to_bf16(1.0f - d);
            out.bh_bf16[static_cast<size_t>(i) * side + c] = f32_to_bf16(d);
        }
    }

    const uint32_t gw_half = gw / 2u;
    out.bw_even_bf16.assign(static_cast<size_t>(gw_half) * side, 0);
    out.bw_odd_bf16.assign(static_cast<size_t>(gw_half) * side, 0);
    for (uint32_t j = 0; j < gw; ++j) {
        uint32_t f = static_cast<uint32_t>(w_idxs[j]);
        uint32_t c = std::min(f + 1u, side - 1u);
        float d = w_idxs[j] - static_cast<float>(f);
        auto& dst = ((j & 1u) == 0u) ? out.bw_even_bf16 : out.bw_odd_bf16;
        uint32_t r = j / 2u;
        if (f == c) {
            dst[static_cast<size_t>(r) * side + f] = f32_to_bf16(1.0f);
        } else {
            dst[static_cast<size_t>(r) * side + f] = f32_to_bf16(1.0f - d);
            dst[static_cast<size_t>(r) * side + c] = f32_to_bf16(d);
        }
    }

    return true;
}

bool preprocess_qwen35_image(const ImageRgb& img, const VisionConfig& vcfg, PreprocessedImage& out,
                             uint64_t min_pixels, uint64_t max_pixels, std::string* err_msg) {
    return preprocess_image<true>(img, vcfg, out, min_pixels, max_pixels, err_msg);
}

bool detail::prepare_vision_input(const ImageRgb& img, const VisionConfig& vcfg, PreprocessedImage& out,
                                  uint64_t min_pixels, uint64_t max_pixels, std::string* err_msg) {
    return preprocess_image<false>(img, vcfg, out, min_pixels, max_pixels, err_msg);
}

int32_t build_mrope_position_ids(const std::vector<uint32_t>& token_ids,
                                 const std::vector<ImageGridDim>& image_grids,
                                 uint32_t image_pad_id,
                                 uint32_t spatial_merge_size,
                                 int32_t start_mrope_pos,
                                 std::vector<int32_t>& out_pos3) {
    const size_t n = token_ids.size();
    out_pos3.assign(n * 3u, 0);
    auto put = [&](size_t row, int32_t t, int32_t h, int32_t w) {
        out_pos3[row] = t;
        out_pos3[n + row] = h;
        out_pos3[2u * n + row] = w;
    };

    size_t st = 0;
    int32_t st_idx = start_mrope_pos;
    size_t img_idx = 0;

    while (st < n) {
        if (img_idx < image_grids.size()) {
            size_t ed = n;
            for (size_t k = st; k < n; ++k) {
                if (token_ids[k] == image_pad_id) {
                    ed = k;
                    break;
                }
            }
            if (ed < n) {
                const auto& g = image_grids[img_idx];
                const int32_t lt = static_cast<int32_t>(g.grid_t);
                const int32_t lh = static_cast<int32_t>(g.grid_h / spatial_merge_size);
                const int32_t lw = static_cast<int32_t>(g.grid_w / spatial_merge_size);
                const size_t block = static_cast<size_t>(lt) * static_cast<size_t>(lh) *
                                     static_cast<size_t>(lw);
                const int32_t text_len = static_cast<int32_t>(ed - st);

                // Text run [st, ed), including <|vision_start|>
                for (size_t k = st; k < ed; ++k) {
                    int32_t p = st_idx + static_cast<int32_t>(k - st);
                    put(k, p, p, p);
                }

                // 3D image token block (t-major, then h, then w)
                size_t row = ed;
                for (int32_t ti = 0; ti < lt; ++ti) {
                    for (int32_t hi = 0; hi < lh; ++hi) {
                        for (int32_t wi = 0; wi < lw; ++wi) {
                            if (row >= n) break;
                            put(row, st_idx + text_len + ti,
                                st_idx + text_len + hi,
                                st_idx + text_len + wi);
                            ++row;
                        }
                    }
                }
                st_idx += text_len + std::max({lt, lh, lw});
                st = ed + block;
                ++img_idx;
                continue;
            }
        }
        // Remaining text tokens
        for (size_t k = st; k < n; ++k) {
            int32_t p = st_idx + static_cast<int32_t>(k - st);
            put(k, p, p, p);
        }
        st_idx += static_cast<int32_t>(n - st);
        break;
    }
    return st_idx;
}

// ============================================================================
// 4-Core NPU ViT Layouts & JIT Builders
// ============================================================================

static uint32_t packed_patches(uint32_t h, uint32_t w, uint32_t images) {
    if (!h || !w || !images || images > kMaxVisionImages ||
        uint64_t(h) * w > (images == 1 ? UINT32_MAX : kMaxPackedPatches / images) ||
        (images > 1 && ((h | w) & 1u || h * w <= 4)))
        throw std::invalid_argument("invalid packed vision grid");
    return h * w * images;
}

VitActLayout plan_vit_act_layout(uint32_t grid_h, uint32_t grid_w,
                                 const VisionConfig& vcfg, uint32_t images) {
    VitActLayout l;
    l.images = images;
    const uint32_t S = packed_patches(grid_h, grid_w, images);
    const uint32_t H = vcfg.hidden_size;
    const uint32_t F = vcfg.ffn_size;
    const uint32_t D = vcfg.head_dim;
    const uint32_t npos = vcfg.num_position_embeddings ? vcfg.num_position_embeddings : 2304u;
    const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(npos))));

    plan_vision_attention_scratch(S / images, D, l.s_pad, l.b_kv);

    uint64_t cur = 0;
    auto alloc_bytes = [&](uint64_t bytes) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(bytes), 4096u);
        return off;
    };

    l.hidden = alloc_bytes(static_cast<uint64_t>(S) * H * 2ULL);
    l.norm = alloc_bytes(static_cast<uint64_t>(S) * H * 2ULL);
    l.qkv = alloc_bytes(static_cast<uint64_t>(S) * 3ULL * H * 2ULL);
    l.k_rot = alloc_bytes(static_cast<uint64_t>(vcfg.n_heads) * l.s_pad * D * 2ULL);
    l.v_pad = alloc_bytes(static_cast<uint64_t>(vcfg.n_heads) * l.s_pad * D * 2ULL);
    l.attn_out = alloc_bytes(static_cast<uint64_t>(S) * H * 2ULL);
    l.proj_tmp = alloc_bytes(static_cast<uint64_t>(S) * H * 2ULL);

    uint64_t ffn_bytes = static_cast<uint64_t>(S) * F * 2ULL;
    uint64_t th_bytes = static_cast<uint64_t>(grid_h) * images * side * H * 2ULL;
    uint64_t merge_bytes = static_cast<uint64_t>(S / 4u) * (4ULL * H) * 2ULL;
    l.ffn_mid = alloc_bytes(std::max({ffn_bytes, th_bytes, merge_bytes}));
    l.th_scratch = l.ffn_mid; // Disjoint lifetime (stem only vs blocks/merger)
    l.total_bytes = cur;
    return l;
}

VitDynamicLayout plan_vit_dynamic_layout(uint32_t grid_h, uint32_t grid_w,
                                         const VisionConfig& vcfg, uint32_t images) {
    VitDynamicLayout l;
    l.images = images;
    const uint32_t S = packed_patches(grid_h, grid_w, images) / images;
    const uint32_t p = vcfg.patch_size ? vcfg.patch_size : 16u;
    const uint32_t tc = vcfg.temporal_patch_size ? vcfg.temporal_patch_size : 2u;
    const uint32_t patch_dim = 3u * tc * p * p;
    const uint32_t D = vcfg.head_dim;
    const uint32_t npos = vcfg.num_position_embeddings ? vcfg.num_position_embeddings : 2304u;
    const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(npos))));
    uint32_t s_pad = 0, b_kv = 0;
    plan_vision_attention_scratch(S, D, s_pad, b_kv);

    uint64_t cur = 0;
    auto alloc_bytes = [&](uint64_t bytes) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(bytes), 256u);
        return off;
    };

    l.pixels_off = alloc_bytes(static_cast<uint64_t>(S) * images * patch_dim * 2ULL);
    l.bh_off = alloc_bytes(static_cast<uint64_t>(grid_h) * images * side * 2ULL);
    l.bw_even_off = alloc_bytes(static_cast<uint64_t>(grid_w / 2u) * side * 2ULL);
    l.bw_odd_off = alloc_bytes(static_cast<uint64_t>(grid_w / 2u) * side * 2ULL);
    l.rope_cos_off = alloc_bytes(static_cast<uint64_t>(S) * (D / 2u) * 4ULL);
    l.rope_sin_off = alloc_bytes(static_cast<uint64_t>(S) * (D / 2u) * 4ULL);
    l.tail_mask_off = alloc_bytes(static_cast<uint64_t>(b_kv) * 4ULL);
    l.total_bytes = align_up_sz(static_cast<size_t>(cur), 4096u);
    return l;
}

void fill_vit_dynamic_buffer(std::vector<uint8_t>& out_buf,
                             const VitDynamicLayout& dyn,
                             const PreprocessedImage& prep,
                             const VisionConfig& vcfg) {
    fill_vit_dynamic_batch(out_buf, dyn, &prep, 1, vcfg);
}

void fill_vit_dynamic_batch(std::vector<uint8_t>& out_buf, const VitDynamicLayout& dyn,
                            const PreprocessedImage* items, uint32_t count,
                            const VisionConfig& vcfg) {
    out_buf.assign(static_cast<size_t>(dyn.total_bytes), 0);
    detail::write_vision_inputs(out_buf.data(), out_buf.size(), dyn, items, count, vcfg);
}

void detail::write_vision_inputs(uint8_t* dst, size_t capacity, const VitDynamicLayout& dyn,
                                 const PreprocessedImage* items, uint32_t count, const VisionConfig& vcfg) {
    if (!dst || capacity < dyn.total_bytes) throw std::invalid_argument("short vision buffer");
    if (!items || !count || count != dyn.images || count > kMaxVisionImages)
        throw std::invalid_argument("invalid number of vision inputs");
    const auto& prep = items[0];

    auto copy_at = [&](uint64_t off, const void* src, size_t nbytes) {
        if (off > capacity || nbytes > capacity - off)
            throw std::invalid_argument("vision input exceeds dynamic buffer");
        if (nbytes > 0) std::memcpy(dst + off, src, nbytes);
    };
    const auto pixels = prep.pixels_bf16.size() * sizeof(uint16_t);
    const auto bh = prep.bh_bf16.size() * sizeof(uint16_t);
    for (uint32_t i = 0; i < count; ++i) {
        if (items[i].grid_h != prep.grid_h || items[i].grid_w != prep.grid_w ||
            items[i].pixels_bf16.size() != prep.pixels_bf16.size() ||
            items[i].bh_bf16.size() != prep.bh_bf16.size())
            throw std::invalid_argument("vision batch requires equal grids");
        copy_at(dyn.pixels_off + i * pixels, items[i].pixels_bf16.data(), pixels);
        copy_at(dyn.bh_off + i * bh, items[i].bh_bf16.data(), bh);
    }
    copy_at(dyn.bw_even_off, prep.bw_even_bf16.data(), prep.bw_even_bf16.size() * sizeof(uint16_t));
    copy_at(dyn.bw_odd_off, prep.bw_odd_bf16.data(), prep.bw_odd_bf16.size() * sizeof(uint16_t));
    copy_at(dyn.rope_cos_off, prep.rope_cos.data(), prep.rope_cos.size() * sizeof(float));
    copy_at(dyn.rope_sin_off, prep.rope_sin.data(), prep.rope_sin.size() * sizeof(float));

    uint32_t s_pad = 0, b_kv = 0;
    plan_vision_attention_scratch(prep.num_patches, vcfg.head_dim, s_pad, b_kv);
    if (dyn.tail_mask_off > capacity || b_kv * sizeof(float) > capacity - dyn.tail_mask_off)
        throw std::invalid_argument("vision mask exceeds dynamic buffer");
    uint32_t rem = prep.num_patches % b_kv;
    if (rem == 0) rem = b_kv;
    auto* mask = reinterpret_cast<float*>(dst + dyn.tail_mask_off);
    for (uint32_t k = 0; k < b_kv; ++k) {
        mask[k] = (k < rem) ? 0.0f : -1e9f;
    }
}

MultiCoreCmdBuffer jit_vit_stem_4core(uint32_t grid_h, uint32_t grid_w,
                                      const VisionConfig& vcfg,
                                      const VitActLayout& act,
                                      const VitDynamicLayout& dyn,
                                      const VitWeightOffsets& w,
                                      uint32_t num_cores,
                                      uint32_t core_start) {
    MultiCoreCmdBuffer cmd(num_cores, core_start);
    const uint32_t S = packed_patches(grid_h, grid_w, act.images);
    if (act.images != dyn.images) throw std::invalid_argument("inconsistent vision batch");
    const uint32_t p = vcfg.patch_size ? vcfg.patch_size : 16u;
    const uint32_t tc = vcfg.temporal_patch_size ? vcfg.temporal_patch_size : 2u;
    const uint32_t patch_dim = 3u * tc * p * p;
    const uint32_t npos = vcfg.num_position_embeddings ? vcfg.num_position_embeddings : 2304u;
    const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(npos))));

    cmd.emit_all_cores_barrier(0x18);

    // 1. Patch Embedding: pixels [S, 1536] @ W_patch [1024, 1536]^T + patch_b -> hidden [S, 1024]
    {
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.rows_per_item = S / act.images;
        mm.K = patch_dim;
        mm.N = vcfg.hidden_size;
        mm.tag_input = kTagVitDynamic;
        mm.offset_input = dyn.pixels_off;
        mm.tag_output = kTagVitAct;
        mm.offset_output = act.hidden;
        mm.tag_weight = kTagVitWeights;
        mm.offset_weight = w.patch_w;
        mm.has_bias = true;
        mm.tag_bias = kTagVitWeights;
        mm.offset_bias = w.patch_b;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(0x19);
    }

    // 2. 4-Core NPU 2D Learned Position Embedding Bilinear Interpolation + Residual Add into hidden
    {
        PosEmbedBilinearConfig pe;
        pe.side = side;
        pe.grid_h = grid_h * act.images;
        pe.grid_w = grid_w;
        pe.hidden = vcfg.hidden_size;
        pe.spatial_merge = vcfg.spatial_merge_size;
        pe.tag_pos_table = kTagVitWeights;
        pe.offset_pos_table = w.pos_emb_w;
        pe.tag_weights_hw = kTagVitDynamic;
        pe.offset_bh = dyn.bh_off;
        pe.offset_bw_even = dyn.bw_even_off;
        pe.offset_bw_odd = dyn.bw_odd_off;
        pe.tag_scratch = kTagVitAct;
        pe.offset_th_scratch = act.th_scratch;
        pe.tag_patch_emb = kTagVitAct;
        pe.offset_patch_emb = act.hidden;
        pe.emit_end_barrier = true;
        pe.barrier_msg_id = 0x1A;
        emit_pos_embed_bilinear_4core(cmd, pe);
    }

    cmd.finalize();
    return cmd;
}

MultiCoreCmdBuffer jit_vit_block_4core(uint32_t S,
                                       const VisionConfig& vcfg,
                                       const VitActLayout& act,
                                       const VitDynamicLayout& dyn,
                                       const VitBlockWeightOffsets& w,
                                       uint32_t num_cores,
                                       uint32_t core_start) {
    MultiCoreCmdBuffer cmd(num_cores, core_start);
    if (!act.images || act.images != dyn.images || act.images > kMaxVisionImages || S % act.images)
        throw std::invalid_argument("inconsistent vision batch");
    const uint32_t per_image = S / act.images;
    uint16_t msg = 0x18;
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    cmd.emit_all_cores_barrier(next_msg());

    // 1. LN1: hidden -> norm
    {
        LayerNormConfig ln;
        ln.M = S;
        ln.hidden = vcfg.hidden_size;
        ln.eps = vcfg.ln_eps;
        ln.has_bias = true;
        ln.tag_input = kTagVitAct;
        ln.offset_input = act.hidden;
        ln.tag_weight = kTagVitWeights;
        ln.offset_weight = w.ln1_w;
        ln.tag_bias = kTagVitWeights;
        ln.offset_bias = w.ln1_b;
        ln.tag_output = kTagVitAct;
        ln.offset_output = act.norm;
        ln.weight_role = PatchRole::Weight;
        ln.bias_role = PatchRole::Bias;
        ln.patch_slot_id = kVitSlotLn1W;
        ln.bias_slot_id = kVitSlotLn1B;
        ln.emit_end_barrier = true;
        ln.barrier_msg_id = next_msg();
        emit_layernorm_4core(cmd, ln);
    }

    // 2. QKV BF16 Linear + Bias: norm [S, H] -> qkv [S, 3H]
    {
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.rows_per_item = per_image;
        mm.K = vcfg.hidden_size;
        mm.N = 3u * vcfg.hidden_size;
        mm.tag_input = kTagVitAct;
        mm.offset_input = act.norm;
        mm.tag_output = kTagVitAct;
        mm.offset_output = act.qkv;
        mm.tag_weight = kTagVitWeights;
        mm.offset_weight = w.qkv_w;
        mm.has_bias = true;
        mm.tag_bias = kTagVitWeights;
        mm.offset_bias = w.qkv_b;
        mm.patch_slot_id = kVitSlotQkvW;
        mm.bias_slot_id = kVitSlotQkvB;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 3. 4-Core 2D Vision RoPE + Bidirectional Multi-Head Online FlashAttention
    {
        VisionAttentionConfig va;
        va.S = per_image;
        va.n_heads = vcfg.n_heads;
        va.head_dim = vcfg.head_dim;
        va.tag_act = kTagVitAct;
        va.offset_k_rot = act.k_rot;
        va.offset_v_pad = act.v_pad;
        va.tag_rope_mask = kTagVitDynamic;
        va.offset_rope_cos = dyn.rope_cos_off;
        va.offset_rope_sin = dyn.rope_sin_off;
        va.offset_tail_mask = dyn.tail_mask_off;
        va.emit_end_barrier = true;
        // Isolate each bidirectional attention. The barrier permits reuse
        // of K/V scratch, and every image restarts at RoPE position zero.
        const uint64_t stride = uint64_t(per_image) * vcfg.hidden_size * 2;
        for (uint32_t i = 0; i < act.images; ++i) {
            va.offset_qkv = act.qkv + i * 3 * stride;
            va.offset_out = act.attn_out + i * stride;
            va.barrier_msg_id = next_msg();
            emit_vision_attention_4core(cmd, va);
        }
    }

    // 4. Attn Out Proj + Bias: attn_out [S, H] -> proj_tmp [S, H]
    {
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.rows_per_item = per_image;
        mm.K = vcfg.hidden_size;
        mm.N = vcfg.hidden_size;
        mm.tag_input = kTagVitAct;
        mm.offset_input = act.attn_out;
        mm.tag_output = kTagVitAct;
        mm.offset_output = act.proj_tmp;
        mm.tag_weight = kTagVitWeights;
        mm.offset_weight = w.out_w;
        mm.has_bias = true;
        mm.tag_bias = kTagVitWeights;
        mm.offset_bias = w.out_b;
        mm.patch_slot_id = kVitSlotOutW;
        mm.bias_slot_id = kVitSlotOutB;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 5. Fused ResidualAdd + LN2: hidden = hidden + proj_tmp; norm = LayerNorm(hidden, ln2)
    {
        ResidualLayerNormConfig rln;
        rln.M = S;
        rln.hidden = vcfg.hidden_size;
        rln.eps = vcfg.ln_eps;
        rln.has_bias = true;
        rln.tag_a = kTagVitAct;
        rln.tag_b = kTagVitAct;
        rln.tag_weight = kTagVitWeights;
        rln.tag_bias = kTagVitWeights;
        rln.tag_hidden_out = kTagVitAct;
        rln.tag_norm_out = kTagVitAct;
        rln.offset_a = act.hidden;
        rln.offset_b = act.proj_tmp;
        rln.offset_weight = w.ln2_w;
        rln.offset_bias = w.ln2_b;
        rln.offset_hidden_out = act.hidden;
        rln.offset_norm_out = act.norm;
        rln.weight_role = PatchRole::Weight;
        rln.bias_role = PatchRole::Bias;
        rln.patch_slot_id = kVitSlotLn2W;
        rln.bias_slot_id = kVitSlotLn2B;
        rln.emit_end_barrier = true;
        rln.barrier_msg_id = next_msg();
        emit_residual_layernorm_4core(cmd, rln);
    }

    // 6. FFN Up + Bias + Fused GELU(tanh): norm [S, H] -> ffn_mid [S, F]
    {
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.rows_per_item = per_image;
        mm.K = vcfg.hidden_size;
        mm.N = vcfg.ffn_size;
        mm.tag_input = kTagVitAct;
        mm.offset_input = act.norm;
        mm.tag_output = kTagVitAct;
        mm.offset_output = act.ffn_mid;
        mm.tag_weight = kTagVitWeights;
        mm.offset_weight = w.up_w;
        mm.has_bias = true;
        mm.tag_bias = kTagVitWeights;
        mm.offset_bias = w.up_b;
        mm.post_act = MatMulPostAct::GeluTanh;
        mm.patch_slot_id = kVitSlotUpW;
        mm.bias_slot_id = kVitSlotUpB;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 7. FFN Down + Bias + Fused Residual Add: hidden = (ffn_mid @ down_w^T + down_b) + hidden
    {
        Bf16MatMulConfig mm;
        mm.M = S;
        mm.rows_per_item = per_image;
        mm.K = vcfg.ffn_size;
        mm.N = vcfg.hidden_size;
        mm.tag_input = kTagVitAct;
        mm.offset_input = act.ffn_mid;
        mm.tag_output = kTagVitAct;
        mm.offset_output = act.hidden;
        mm.tag_weight = kTagVitWeights;
        mm.offset_weight = w.down_w;
        mm.has_bias = true;
        mm.tag_bias = kTagVitWeights;
        mm.offset_bias = w.down_b;
        mm.fuse_residual = true;
        mm.tag_residual = kTagVitAct;
        mm.offset_residual = act.hidden;
        mm.patch_slot_id = kVitSlotDownW;
        mm.bias_slot_id = kVitSlotDownB;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(next_msg());
    }

    cmd.finalize();
    return cmd;
}

size_t patch_vit_block_cmd_buffer(MultiCoreCmdBuffer& cmd_buf,
                                  const VitBlockWeightOffsets& w) {
    size_t n = 0;
    n += cmd_buf.patch_addresses(PatchRole::Weight, kTagVitWeights, w.ln1_w, kVitSlotLn1W);
    n += cmd_buf.patch_addresses(PatchRole::Bias, kTagVitWeights, w.ln1_b, kVitSlotLn1B);
    n += cmd_buf.patch_addresses(PatchRole::Weight, kTagVitWeights, w.qkv_w, kVitSlotQkvW);
    n += cmd_buf.patch_addresses(PatchRole::Bias, kTagVitWeights, w.qkv_b, kVitSlotQkvB);
    n += cmd_buf.patch_addresses(PatchRole::Weight, kTagVitWeights, w.out_w, kVitSlotOutW);
    n += cmd_buf.patch_addresses(PatchRole::Bias, kTagVitWeights, w.out_b, kVitSlotOutB);
    n += cmd_buf.patch_addresses(PatchRole::Weight, kTagVitWeights, w.ln2_w, kVitSlotLn2W);
    n += cmd_buf.patch_addresses(PatchRole::Bias, kTagVitWeights, w.ln2_b, kVitSlotLn2B);
    n += cmd_buf.patch_addresses(PatchRole::Weight, kTagVitWeights, w.up_w, kVitSlotUpW);
    n += cmd_buf.patch_addresses(PatchRole::Bias, kTagVitWeights, w.up_b, kVitSlotUpB);
    n += cmd_buf.patch_addresses(PatchRole::Weight, kTagVitWeights, w.down_w, kVitSlotDownW);
    n += cmd_buf.patch_addresses(PatchRole::Bias, kTagVitWeights, w.down_b, kVitSlotDownB);
    return n;
}

MultiCoreCmdBuffer jit_vit_merger_4core(uint32_t S,
                                        const VisionConfig& vcfg,
                                        const VitActLayout& act,
                                        const VitWeightOffsets& w,
                                        bool merger_use_erf_gelu,
                                        uint32_t num_cores,
                                        uint32_t core_start) {
    MultiCoreCmdBuffer cmd(num_cores, core_start);
    const uint32_t m2 = vcfg.spatial_merge_size * vcfg.spatial_merge_size; // 4
    if (!act.images || act.images > kMaxVisionImages || !m2 || S % act.images || (S / act.images) % m2)
        throw std::invalid_argument("incomplete vision merge group");
    const uint32_t S_merged = S / m2;
    const uint32_t merge_dim = vcfg.hidden_size * m2; // 4096

    cmd.emit_all_cores_barrier(0x18);

    // 1. Post-LN on [S, H]: hidden -> norm
    // Because patches are already in 2x2 merge-block order, norm [S, H] IS zero-copy [S/4, 4H]!
    {
        LayerNormConfig ln;
        ln.M = S;
        ln.hidden = vcfg.hidden_size;
        ln.eps = vcfg.ln_eps;
        ln.has_bias = true;
        ln.tag_input = kTagVitAct;
        ln.offset_input = act.hidden;
        ln.tag_weight = kTagVitWeights;
        ln.offset_weight = w.post_ln_w;
        ln.tag_bias = kTagVitWeights;
        ln.offset_bias = w.post_ln_b;
        ln.tag_output = kTagVitAct;
        ln.offset_output = act.norm;
        ln.weight_role = PatchRole::None;
        ln.bias_role = PatchRole::None;
        ln.emit_end_barrier = true;
        ln.barrier_msg_id = 0x19;
        emit_layernorm_4core(cmd, ln);
    }

    // 2. Merger FC1 + Bias + GELU: norm [S/4, 4096] -> ffn_mid [S/4, 4096]
    {
        Bf16MatMulConfig mm;
        mm.M = S_merged;
        mm.rows_per_item = S_merged / act.images;
        mm.K = merge_dim;
        mm.N = merge_dim;
        mm.tag_input = kTagVitAct;
        mm.offset_input = act.norm;
        mm.tag_output = kTagVitAct;
        mm.offset_output = act.ffn_mid;
        mm.tag_weight = kTagVitWeights;
        mm.offset_weight = w.mm0_w;
        mm.has_bias = true;
        mm.tag_bias = kTagVitWeights;
        mm.offset_bias = w.mm0_b;
        mm.post_act = merger_use_erf_gelu ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(0x1A);
    }

    // 3. Merger FC2 + Bias: ffn_mid [S/4, 4096] -> vit_out [S/4, projection_dim]
    {
        Bf16MatMulConfig mm;
        mm.M = S_merged;
        mm.rows_per_item = S_merged / act.images;
        mm.K = merge_dim;
        mm.N = vcfg.projection_dim;
        mm.tag_input = kTagVitAct;
        mm.offset_input = act.ffn_mid;
        mm.tag_output = kTagVitOut;
        mm.offset_output = 0;
        mm.tag_weight = kTagVitWeights;
        mm.offset_weight = w.mm2_w;
        mm.has_bias = true;
        mm.tag_bias = kTagVitWeights;
        mm.offset_bias = w.mm2_b;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(0x1B);
    }

    cmd.finalize();
    return cmd;
}

// ============================================================================
// Pure FP32 CPU Reference for Full Qwen3.5 ViT (host unit testing)
// ============================================================================

std::vector<float> cpu_ref_vit_forward(const GgufFile& mmproj,
                                       const PreprocessedImage& prep) {
    const auto& vc = mmproj.vision_config();
    const uint32_t S = prep.num_patches;
    const uint32_t H = vc.hidden_size;
    const uint32_t F = vc.ffn_size;
    const uint32_t nH = vc.n_heads;
    const uint32_t D = vc.head_dim;
    const uint32_t half_D = D / 2u;
    const uint32_t m = vc.spatial_merge_size;

    auto get_f32 = [&](const std::string& name) -> std::vector<float> {
        const auto* t = mmproj.find_tensor(name);
        if (!t) throw std::runtime_error("cpu_ref_vit_forward missing tensor: " + name);
        return dequantize_tensor_to_f32(*t);
    };

    auto linear = [](const float* x, const float* w, const float* b,
                     uint32_t M, uint32_t K, uint32_t N) -> std::vector<float> {
        std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t r = 0; r < M; ++r) {
            const float* xr = x + static_cast<size_t>(r) * K;
            float* yr = y.data() + static_cast<size_t>(r) * N;
            for (uint32_t n = 0; n < N; ++n) {
                const float* wn = w + static_cast<size_t>(n) * K;
                double acc = b ? static_cast<double>(b[n]) : 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(xr[k]) * wn[k];
                yr[n] = static_cast<float>(acc);
            }
        }
        return y;
    };

    auto layernorm = [](const std::vector<float>& x, const std::vector<float>& g,
                        const std::vector<float>& b, uint32_t M, uint32_t C, float eps) {
        std::vector<float> y(x.size());
        for (uint32_t r = 0; r < M; ++r) {
            const float* xr = x.data() + static_cast<size_t>(r) * C;
            float* yr = y.data() + static_cast<size_t>(r) * C;
            double mean = 0.0;
            for (uint32_t c = 0; c < C; ++c) mean += xr[c];
            mean /= static_cast<double>(C);
            double var = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double d = xr[c] - mean;
                var += d * d;
            }
            double inv = 1.0 / std::sqrt(var / static_cast<double>(C) + static_cast<double>(eps));
            for (uint32_t c = 0; c < C; ++c) {
                yr[c] = static_cast<float>((xr[c] - mean) * inv * g[c] + b[c]);
            }
        }
        return y;
    };

    // 1. Patch Embedding
    auto pw0 = get_f32("v.patch_embd.weight");
    auto pw1 = get_f32("v.patch_embd.weight.1");
    auto pb = get_f32("v.patch_embd.bias");
    const uint32_t half_p = prep.patch_dim / 2u;
    std::vector<float> pw(static_cast<size_t>(H) * prep.patch_dim);
    for (uint32_t o = 0; o < H; ++o) {
        std::memcpy(pw.data() + static_cast<size_t>(o) * prep.patch_dim,
                    pw0.data() + static_cast<size_t>(o) * half_p, half_p * sizeof(float));
        std::memcpy(pw.data() + static_cast<size_t>(o) * prep.patch_dim + half_p,
                    pw1.data() + static_cast<size_t>(o) * half_p, half_p * sizeof(float));
    }
    std::vector<float> h = linear(prep.pixels_f32.data(), pw.data(), pb.data(), S, prep.patch_dim, H);

    // 2. 2D Learned Pos Embed Bilinear Interpolation + Add
    auto pos_tab = get_f32("v.position_embd.weight");
    const uint32_t side = prep.pos_grid_side;
    std::vector<float> th(static_cast<size_t>(prep.grid_h) * side * H, 0.0f);
    for (uint32_t y = 0; y < prep.grid_h; ++y) {
        for (uint32_t sx = 0; sx < side; ++sx) {
            float* dst = th.data() + (static_cast<size_t>(y) * side + sx) * H;
            for (uint32_t sy = 0; sy < side; ++sy) {
                float wt = bf16_to_f32(prep.bh_bf16[static_cast<size_t>(y) * side + sy]);
                if (wt == 0.0f) continue;
                const float* src = pos_tab.data() + (static_cast<size_t>(sy) * side + sx) * H;
                for (uint32_t c = 0; c < H; ++c) dst[c] += wt * src[c];
            }
        }
    }
    const uint32_t gw_half = prep.grid_w / 2u;
    for (uint32_t y = 0; y < prep.grid_h; ++y) {
        const uint32_t i_blk = y / m, i2 = y % m;
        for (uint32_t x = 0; x < prep.grid_w; ++x) {
            const uint32_t j_blk = x / m, j2 = x % m;
            const auto& bw = ((x & 1u) == 0u) ? prep.bw_even_bf16 : prep.bw_odd_bf16;
            const uint32_t r_w = x / 2u;
            const size_t row = ((static_cast<size_t>(i_blk) * gw_half + j_blk) * m * m) + i2 * m + j2;
            float* dst = h.data() + row * H;
            for (uint32_t sx = 0; sx < side; ++sx) {
                float wt = bf16_to_f32(bw[static_cast<size_t>(r_w) * side + sx]);
                if (wt == 0.0f) continue;
                const float* src = th.data() + (static_cast<size_t>(y) * side + sx) * H;
                for (uint32_t c = 0; c < H; ++c) dst[c] += wt * src[c];
            }
        }
    }

    // 3. ViT Blocks
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (uint32_t l = 0; l < vc.n_layers; ++l) {
        std::string pfx = "v.blk." + std::to_string(l) + ".";
        auto x_ln = layernorm(h, get_f32(pfx + "ln1.weight"), get_f32(pfx + "ln1.bias"), S, H, vc.ln_eps);
        auto qkv = linear(x_ln.data(), get_f32(pfx + "attn_qkv.weight").data(),
                          get_f32(pfx + "attn_qkv.bias").data(), S, H, 3u * H);

        // Apply 2D NEOX RoPE to Q & K
        for (uint32_t s = 0; s < S; ++s) {
            const float* cs = prep.rope_cos.data() + static_cast<size_t>(s) * half_D;
            const float* sn = prep.rope_sin.data() + static_cast<size_t>(s) * half_D;
            for (uint32_t hd = 0; hd < nH; ++hd) {
                for (uint32_t qk = 0; qk < 2u; ++qk) {
                    float* v = qkv.data() + static_cast<size_t>(s) * 3u * H + qk * H + hd * D;
                    for (uint32_t i = 0; i < half_D; ++i) {
                        float x0 = v[i], x1 = v[i + half_D];
                        v[i] = x0 * cs[i] - x1 * sn[i];
                        v[i + half_D] = x1 * cs[i] + x0 * sn[i];
                    }
                }
            }
        }

        // Bidirectional MHA
        std::vector<float> aout(static_cast<size_t>(S) * H, 0.0f);
        std::vector<double> scores(S);
        for (uint32_t hd = 0; hd < nH; ++hd) {
            for (uint32_t qs = 0; qs < S; ++qs) {
                const float* qv = qkv.data() + static_cast<size_t>(qs) * 3u * H + hd * D;
                double mx = -1e30;
                for (uint32_t ks = 0; ks < S; ++ks) {
                    const float* kv = qkv.data() + static_cast<size_t>(ks) * 3u * H + H + hd * D;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                    scores[ks] = dot * scale;
                    if (scores[ks] > mx) mx = scores[ks];
                }
                double sum = 0.0;
                for (uint32_t ks = 0; ks < S; ++ks) {
                    scores[ks] = std::exp(scores[ks] - mx);
                    sum += scores[ks];
                }
                float* ov = aout.data() + static_cast<size_t>(qs) * H + hd * D;
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t ks = 0; ks < S; ++ks) {
                        const float* vv = qkv.data() + static_cast<size_t>(ks) * 3u * H + 2u * H + hd * D;
                        acc += (scores[ks] / sum) * vv[d];
                    }
                    ov[d] = static_cast<float>(acc);
                }
            }
        }

        auto proj = linear(aout.data(), get_f32(pfx + "attn_out.weight").data(),
                           get_f32(pfx + "attn_out.bias").data(), S, H, H);
        for (size_t i = 0; i < h.size(); ++i) h[i] += proj[i];

        auto x_ln2 = layernorm(h, get_f32(pfx + "ln2.weight"), get_f32(pfx + "ln2.bias"), S, H, vc.ln_eps);
        auto up = linear(x_ln2.data(), get_f32(pfx + "ffn_up.weight").data(),
                         get_f32(pfx + "ffn_up.bias").data(), S, H, F);
        for (float& v : up) v = gelu_tanh_f32(v);
        auto dn = linear(up.data(), get_f32(pfx + "ffn_down.weight").data(),
                         get_f32(pfx + "ffn_down.bias").data(), S, F, H);
        for (size_t i = 0; i < h.size(); ++i) h[i] += dn[i];
    }

    // 4. Post-LN + Merger (mm.0 + GELU(erf) + mm.2)
    auto post = layernorm(h, get_f32("v.post_ln.weight"), get_f32("v.post_ln.bias"), S, H, vc.ln_eps);
    const uint32_t S_m = S / (m * m);
    const uint32_t M_dim = H * m * m;
    auto m0 = linear(post.data(), get_f32("mm.0.weight").data(),
                     get_f32("mm.0.bias").data(), S_m, M_dim, M_dim);
    for (float& v : m0) v = gelu_erf_f32(v);
    return linear(m0.data(), get_f32("mm.2.weight").data(),
                  get_f32("mm.2.bias").data(), S_m, M_dim, vc.projection_dim);
}

} // namespace cv84x6
