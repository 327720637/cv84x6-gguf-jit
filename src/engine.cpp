#include "cv84x6/engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace cv84x6 {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct PackedLayerStage {
    LayerQuantSpec quant;
    LayerWeightOffsets rel_offsets;
    std::vector<uint8_t> blob;
};

PackedLayerStage repack_single_layer(const GgufFile& gguf, uint32_t layer_idx,
                                     const RepackOptions& repack_opts) {
    PackedLayerStage out;
    const auto& mc = gguf.model_config();
    const bool is_gdn = mc.is_gdn_layer(layer_idx);
    out.quant.is_gdn = is_gdn;
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";
    out.blob.reserve(is_gdn ? 80 * 1024 * 1024 : 64 * 1024 * 1024);

    auto append_aligned = [&](const void* ptr, size_t nbytes) -> uint64_t {
        size_t off = align_up_sz(out.blob.size(), 256u);
        out.blob.resize(off + nbytes, 0);
        std::memcpy(out.blob.data() + off, ptr, nbytes);
        return static_cast<uint64_t>(off);
    };
    auto pack_norm = [&](const std::string& name) -> uint64_t {
        const auto* t = gguf.find_tensor(name);
        if (!t) throw std::runtime_error("Missing norm tensor: " + name);
        auto f = dequantize_tensor_to_f32(*t);
        return append_aligned(f.data(), f.size() * sizeof(float));
    };
    auto pack_lin = [&](const std::string& name, uint32_t& bits_out,
                        uint64_t& w_off, uint64_t& q_off) {
        const auto* t = gguf.find_tensor(name);
        if (!t) throw std::runtime_error("Missing linear tensor: " + name);
        auto dq = repack_tensor_to_dq2(*t, repack_opts);
        bits_out = dq.weight_bits;
        out.quant.group_size = dq.group_size;
        w_off = append_aligned(dq.weights.data(), dq.weights.size());
        q_off = append_aligned(dq.scale_zp.data(), dq.scale_zp.size() * sizeof(uint32_t));
    };

    out.rel_offsets.attn_norm_w = pack_norm(pfx + "attn_norm.weight");

    if (is_gdn) {
        pack_lin(pfx + "attn_qkv.weight", out.quant.qkv_bits, out.rel_offsets.qkv_w, out.rel_offsets.qkv_q);
        pack_lin(pfx + "attn_gate.weight", out.quant.z_bits, out.rel_offsets.z_w, out.rel_offsets.z_q);
        pack_lin(pfx + "ssm_alpha.weight", out.quant.alpha_bits, out.rel_offsets.alpha_w, out.rel_offsets.alpha_q);
        pack_lin(pfx + "ssm_beta.weight", out.quant.beta_bits, out.rel_offsets.beta_w, out.rel_offsets.beta_q);

        // Repack ssm_conv1d.weight from [conv_dim, conv_k] -> time-major [conv_k, conv_dim] F32
        const auto* conv_t = gguf.find_tensor(pfx + "ssm_conv1d.weight");
        if (!conv_t || conv_t->shape.size() != 2) {
            throw std::runtime_error("Missing or invalid tensor: " + pfx + "ssm_conv1d.weight");
        }
        auto conv_raw = dequantize_tensor_to_f32(*conv_t);
        const size_t conv_dim = static_cast<size_t>(conv_t->shape[0]);
        const size_t conv_k = static_cast<size_t>(conv_t->shape[1]);
        std::vector<float> conv_tm(conv_k * conv_dim);
        for (size_t ch = 0; ch < conv_dim; ++ch) {
            for (size_t k = 0; k < conv_k; ++k) {
                conv_tm[k * conv_dim + ch] = conv_raw[ch * conv_k + k];
            }
        }
        out.rel_offsets.conv_w = append_aligned(conv_tm.data(), conv_tm.size() * sizeof(float));
        out.rel_offsets.neg_a = pack_norm(pfx + "ssm_a");
        out.rel_offsets.dt_bias = pack_norm(pfx + "ssm_dt.bias");
        out.rel_offsets.ssm_norm_w = pack_norm(pfx + "ssm_norm.weight");
        pack_lin(pfx + "ssm_out.weight", out.quant.ssm_out_bits,
                 out.rel_offsets.ssm_out_w, out.rel_offsets.ssm_out_q);
    } else {
        pack_lin(pfx + "attn_q.weight", out.quant.q_bits, out.rel_offsets.q_w, out.rel_offsets.q_q);
        pack_lin(pfx + "attn_k.weight", out.quant.k_bits, out.rel_offsets.k_w, out.rel_offsets.k_q);
        pack_lin(pfx + "attn_v.weight", out.quant.v_bits, out.rel_offsets.v_w, out.rel_offsets.v_q);
        if (gguf.find_tensor(pfx + "attn_q_norm.weight")) {
            out.rel_offsets.q_norm_w = pack_norm(pfx + "attn_q_norm.weight");
            out.rel_offsets.k_norm_w = pack_norm(pfx + "attn_k_norm.weight");
        }
        pack_lin(pfx + "attn_output.weight", out.quant.o_bits, out.rel_offsets.o_w, out.rel_offsets.o_q);
    }

    if (gguf.find_tensor(pfx + "ffn_norm.weight")) {
        out.rel_offsets.ffn_norm_w = pack_norm(pfx + "ffn_norm.weight");
    } else {
        out.rel_offsets.ffn_norm_w = pack_norm(pfx + "post_attention_norm.weight");
    }
    pack_lin(pfx + "ffn_gate.weight", out.quant.gate_bits, out.rel_offsets.gate_w, out.rel_offsets.gate_q);
    pack_lin(pfx + "ffn_up.weight", out.quant.up_bits, out.rel_offsets.up_w, out.rel_offsets.up_q);
    pack_lin(pfx + "ffn_down.weight", out.quant.down_bits, out.rel_offsets.down_w, out.rel_offsets.down_q);
    return out;
}

LayerWeightOffsets shift_offsets(const LayerWeightOffsets& r, uint64_t base) {
    LayerWeightOffsets o = r;
    o.attn_norm_w += base;
    o.q_w += base; o.q_q += base;
    o.k_w += base; o.k_q += base;
    o.v_w += base; o.v_q += base;
    o.q_norm_w += base;
    o.k_norm_w += base;
    o.o_w += base; o.o_q += base;
    o.qkv_w += base; o.qkv_q += base;
    o.z_w += base; o.z_q += base;
    o.alpha_w += base; o.alpha_q += base;
    o.beta_w += base; o.beta_q += base;
    o.conv_w += base;
    o.neg_a += base;
    o.dt_bias += base;
    o.ssm_norm_w += base;
    o.ssm_out_w += base; o.ssm_out_q += base;
    o.ffn_norm_w += base;
    o.gate_w += base; o.gate_q += base;
    o.up_w += base; o.up_q += base;
    o.down_w += base; o.down_q += base;
    return o;
}

size_t uploaded_cmd_ion_size(const UploadedCmdBuffer& up) {
    size_t s = 0;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        s += up.bdc[c].size() + up.gdma[c].size();
    }
    return s;
}

uint64_t xorshift64(uint64_t& s) {
    if (s == 0) s = 88172645463325252ULL;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

} // namespace

uint32_t GgufJitEngine::choose_decode_kv_bucket(uint32_t pos, uint32_t max_seq) {
    uint32_t need = pos + 1;
    uint32_t bucket = 64u;
    while (bucket < need && bucket < max_seq) {
        bucket *= 2u;
    }
    return std::min(align_up(bucket, 64u), align_up(max_seq, 64u));
}

bool GgufJitEngine::load(const std::string& gguf_path, const EngineOptions& opts,
                         std::string* err_msg) {
    auto t_total0 = Clock::now();
    opts_ = opts;
    opts_.max_seq = align_up(opts_.max_seq, 64u);
    int nt = opts_.num_threads;
    if (nt <= 0) {
        nt = static_cast<int>(std::thread::hardware_concurrency());
        if (nt <= 0) nt = 8;
    }

    decode_plans_.clear();
    prefill_plans_.clear();
    tail_prefill_plan_ = UploadedCmdBuffer{};
    tail_prefill_key_ = 0;
    cached_cmd_ion_bytes_ = 0;
    cur_pos_ = 0;
    load_stats_ = LoadBreakdown{};

    // 1. mmap & parse GGUF
    auto t_mmap0 = Clock::now();
    if (!gguf_.open(gguf_path, err_msg)) {
        return false;
    }
    auto t_mmap1 = Clock::now();
    load_stats_.mmap_ms = ms_since(t_mmap0, t_mmap1);

    const auto& mc = gguf_.model_config();
    if (mc.n_layers == 0 || mc.hidden_size == 0 || mc.ffn_size == 0) {
        if (err_msg) *err_msg = "Incomplete ModelConfig in GGUF";
        return false;
    }
    if (opts_.prefill_chunk == 0) {
        opts_.prefill_chunk = (mc.is_qwen35() && opts_.enable_wy_prefill) ? 512u : 64u;
    }
    if (opts_.prefill_chunk > opts_.max_seq) {
        opts_.prefill_chunk = opts_.max_seq;
    }

    const auto* lm_tensor = gguf_.find_tensor("output.weight");
    if (!lm_tensor) lm_tensor = gguf_.find_tensor("token_embd.weight");
    if (!lm_tensor) {
        if (err_msg) *err_msg = "Missing output.weight and token_embd.weight";
        return false;
    }
    const auto* out_norm_tensor = gguf_.find_tensor("output_norm.weight");
    if (!out_norm_tensor) {
        if (err_msg) *err_msg = "Missing output_norm.weight";
        return false;
    }
    vocab_size_ = static_cast<uint32_t>(lm_tensor->shape[0]);

    // 2. Parallel 8-core ARM repacking of all 28 layers + lm_head (and concurrent tokenizer load!)
    auto t_repack0 = Clock::now();

    std::vector<PackedLayerStage> layer_stages(mc.n_layers);
    Dq2PackedWeight lm_head_packed;
    std::vector<float> out_norm_f32;
    bool tok_ok = false;
    std::string tok_err;
    double tok_ms = 0.0;

    const RepackOptions layer_repack_opts{opts_.enable_q5k_unpack, opts_.enable_q6k_unpack};
    const RepackOptions lm_repack_opts{opts_.enable_q5k_unpack, opts_.enable_q6k_lmhead_unpack};

    // Pre-allocate lm_head output arrays so worker slices write directly with zero extra copy
    const uint32_t lm_N = static_cast<uint32_t>(lm_tensor->shape[0]);
    const uint32_t lm_K = static_cast<uint32_t>(lm_tensor->shape[1]);
    size_t lm_bs = 0, lm_ts = 0;
    ggml_type_block_info(lm_tensor->type, lm_bs, lm_ts);
    const size_t lm_raw_row_bytes = (static_cast<size_t>(lm_K) / lm_bs) * lm_ts;
    uint32_t lm_wbits = 8u;
    if (lm_tensor->type == GgmlType::Q4_K || lm_tensor->type == GgmlType::Q4_0 ||
        lm_tensor->type == GgmlType::Q4_1) {
        lm_wbits = 4u;
    } else if (lm_tensor->type == GgmlType::Q5_K && lm_repack_opts.compact_q5k) {
        lm_wbits = 5u;
    } else if (lm_tensor->type == GgmlType::Q6_K && lm_repack_opts.compact_q6k) {
        lm_wbits = 6u;
    }
    lm_head_packed.N = lm_N;
    lm_head_packed.K = lm_K;
    lm_head_packed.group_size = 32;
    lm_head_packed.weight_bits = lm_wbits;
    lm_head_packed.weight_signed = false;
    const size_t lm_p0_kb = lm_head_packed.plane0_k_bytes();
    const size_t lm_p1_kb = lm_head_packed.plane1_k_bytes();
    const size_t lm_p1_off = lm_head_packed.plane1_byte_offset();
    const size_t lm_ng = lm_head_packed.num_groups();
    lm_head_packed.weights.resize(static_cast<size_t>(lm_N) * (lm_p0_kb + lm_p1_kb));
    lm_head_packed.scale_zp.resize(static_cast<size_t>(lm_N) * lm_ng);
    lm_head_bits_ = lm_head_packed.weight_bits;

    // Work-stealing queue:
    //   [0 .. mc.n_layers - 1]                  : repack layer i
    //   [mc.n_layers .. mc.n_layers + kLmSlices-1] : repack lm_head row slice
    //   [mc.n_layers + kLmSlices]               : load tokenizer + output_norm
    const uint32_t kLmSlices = static_cast<uint32_t>(std::max(1, nt * 2));
    const size_t total_tasks = static_cast<size_t>(mc.n_layers) + kLmSlices + 1;
    std::atomic<size_t> next_task{0};
    std::atomic<bool> failed{false};
    std::string worker_err;

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&]() {
            try {
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (tid >= total_tasks) break;

                    if (tid < mc.n_layers) {
                        layer_stages[tid] = repack_single_layer(
                            gguf_, static_cast<uint32_t>(tid), layer_repack_opts);
                    } else if (tid < static_cast<size_t>(mc.n_layers) + kLmSlices) {
                        uint32_t s = static_cast<uint32_t>(tid - mc.n_layers);
                        uint32_t chunk = div_up(lm_N, kLmSlices);
                        uint32_t r0 = s * chunk;
                        uint32_t r1 = std::min(lm_N, r0 + chunk);
                        if (r0 < r1) {
                            GgufTensorInfo slice = *lm_tensor;
                            slice.shape = {r1 - r0, lm_K};
                            slice.data = lm_tensor->data + static_cast<size_t>(r0) * lm_raw_row_bytes;
                            auto part = repack_tensor_to_dq2(slice, lm_repack_opts);
                            const size_t rows = static_cast<size_t>(r1 - r0);
                            std::memcpy(lm_head_packed.weights.data() + static_cast<size_t>(r0) * lm_p0_kb,
                                        part.weights.data(), rows * lm_p0_kb);
                            if (lm_p1_kb > 0) {
                                std::memcpy(lm_head_packed.weights.data() + lm_p1_off +
                                                static_cast<size_t>(r0) * lm_p1_kb,
                                            part.weights.data() + rows * lm_p0_kb, rows * lm_p1_kb);
                            }
                            std::memcpy(lm_head_packed.scale_zp.data() + static_cast<size_t>(r0) * lm_ng,
                                        part.scale_zp.data(), part.scale_zp.size() * sizeof(uint32_t));
                        }
                    } else {
                        auto tk0 = Clock::now();
                        tok_ok = tokenizer_.load_from_gguf(gguf_, &tok_err);
                        out_norm_f32 = dequantize_tensor_to_f32(*out_norm_tensor);
                        auto tk1 = Clock::now();
                        tok_ms = ms_since(tk0, tk1);
                    }
                }
            } catch (const std::exception& e) {
                if (!failed.exchange(true)) {
                    worker_err = e.what();
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    if (failed.load()) {
        if (err_msg) *err_msg = "Parallel repack failed: " + worker_err;
        return false;
    }
    if (!tok_ok) {
        if (err_msg) *err_msg = "Tokenizer load failed: " + tok_err;
        return false;
    }

    auto t_repack1 = Clock::now();
    load_stats_.repack_ms = ms_since(t_repack0, t_repack1);
    load_stats_.tokenizer_ms = tok_ms;

    // 3. Allocate & upload ION buffers (layers_weights, head_weights, KV cache, scratch)
    auto t_up0 = Clock::now();
    if (!rt_) {
        rt_ = std::make_unique<BareRuntime>(opts_.dev_id, opts_.fw_path);
    }

    layer_quants_.resize(mc.n_layers);
    layer_offsets_.resize(mc.n_layers);
    std::vector<uint64_t> layer_bases(mc.n_layers, 0);
    size_t total_layer_w_bytes = 0;
    for (uint32_t l = 0; l < mc.n_layers; ++l) {
        size_t base = align_up_sz(total_layer_w_bytes, 4096u);
        layer_bases[l] = static_cast<uint64_t>(base);
        layer_quants_[l] = layer_stages[l].quant;
        layer_offsets_[l] = shift_offsets(layer_stages[l].rel_offsets, layer_bases[l]);
        total_layer_w_bytes = base + layer_stages[l].blob.size();
    }

    layers_weights_ion_ = rt_->alloc_ion(total_layer_w_bytes);
    for (uint32_t l = 0; l < mc.n_layers; ++l) {
        layers_weights_ion_.upload(layer_stages[l].blob.data(),
                                   layer_stages[l].blob.size(),
                                   static_cast<size_t>(layer_bases[l]));
        // Free host stage memory immediately to minimize peak RAM
        layer_stages[l].blob.clear();
        layer_stages[l].blob.shrink_to_fit();
    }

    // Head weights ION: output_norm F32 + lm_head weights + lm_head scale_zp
    output_norm_off_ = 0;
    lm_head_w_off_ = align_up_sz(out_norm_f32.size() * sizeof(float), 256u);
    lm_head_q_off_ = align_up_sz(static_cast<size_t>(lm_head_w_off_) + lm_head_packed.weights.size(), 256u);
    size_t total_head_w_bytes = static_cast<size_t>(lm_head_q_off_) +
                                lm_head_packed.scale_zp.size() * sizeof(uint32_t);
    head_weights_ion_ = rt_->alloc_ion(total_head_w_bytes);
    head_weights_ion_.upload(out_norm_f32.data(), out_norm_f32.size() * sizeof(float),
                             static_cast<size_t>(output_norm_off_));
    head_weights_ion_.upload(lm_head_packed.weights.data(), lm_head_packed.weights.size(),
                             static_cast<size_t>(lm_head_w_off_));
    head_weights_ion_.upload(lm_head_packed.scale_zp.data(),
                             lm_head_packed.scale_zp.size() * sizeof(uint32_t),
                             static_cast<size_t>(lm_head_q_off_));
    lm_head_packed.weights.clear();
    lm_head_packed.weights.shrink_to_fit();
    lm_head_packed.scale_zp.clear();
    lm_head_packed.scale_zp.shrink_to_fit();

    // Detect hybrid FA/GDN layout, QK-Norm, and Gated Full Attention
    fa_layer_index_.assign(mc.n_layers, -1);
    gdn_layer_index_.assign(mc.n_layers, -1);
    n_fa_layers_ = 0;
    n_gdn_layers_ = 0;
    has_qk_norm_ = false;
    has_attn_output_gate_ = false;
    for (uint32_t l = 0; l < mc.n_layers; ++l) {
        if (mc.is_gdn_layer(l)) {
            gdn_layer_index_[l] = static_cast<int32_t>(n_gdn_layers_++);
        } else {
            if (n_fa_layers_ == 0) {
                std::string pfx = "blk." + std::to_string(l) + ".";
                has_qk_norm_ = (gguf_.find_tensor(pfx + "attn_q_norm.weight") != nullptr);
                if (const auto* qt = gguf_.find_tensor(pfx + "attn_q.weight")) {
                    uint64_t q_dim = static_cast<uint64_t>(mc.n_heads) * mc.head_dim;
                    has_attn_output_gate_ = (qt->shape[0] == q_dim * 2ULL);
                }
            }
            fa_layer_index_[l] = static_cast<int32_t>(n_fa_layers_++);
        }
    }

    // Persistent KV Cache ION: [n_fa_layers, n_kv_heads, max_seq, head_dim] BF16
    // Always zero-initialize so masked KV slots (pos >= cur_pos+M) can never contain
    // NaN/Inf leftovers from prior ION allocations (e.g. NaN-poisoned device memory).
    kv_layer_stride_bytes_ = static_cast<uint64_t>(mc.n_kv_heads) * opts_.max_seq * mc.head_dim * 2ULL;
    size_t kv_half_bytes = static_cast<size_t>(std::max(1u, n_fa_layers_)) *
                           static_cast<size_t>(kv_layer_stride_bytes_);
    kv_k_ion_ = rt_->alloc_ion(kv_half_bytes);
    kv_v_ion_ = rt_->alloc_ion(kv_half_bytes);
    kv_k_ion_.zero();
    kv_v_ion_.zero();

    // Persistent GDN State ION (only for hybrid GDN models like Qwen3.5)
    gdn_conv_ion_.release();
    gdn_rec_ion_.release();
    gdn_conv_layer_stride_bytes_ = 0;
    gdn_rec_layer_stride_bytes_ = 0;
    if (n_gdn_layers_ > 0) {
        const uint64_t gdn_key_dim = static_cast<uint64_t>(mc.ssm_group_count) * mc.ssm_state_size;
        const uint64_t gdn_val_dim = static_cast<uint64_t>(mc.ssm_time_step_rank) * mc.ssm_state_size;
        const uint64_t gdn_conv_dim = 2ULL * gdn_key_dim + gdn_val_dim;
        gdn_conv_layer_stride_bytes_ = static_cast<uint64_t>(mc.ssm_conv_kernel) * gdn_conv_dim * 4ULL;
        gdn_rec_layer_stride_bytes_ = static_cast<uint64_t>(mc.ssm_time_step_rank) *
                                      mc.ssm_state_size * mc.ssm_state_size * 4ULL;
        gdn_conv_ion_ = rt_->alloc_ion(static_cast<size_t>(n_gdn_layers_) *
                                       static_cast<size_t>(gdn_conv_layer_stride_bytes_));
        gdn_rec_ion_ = rt_->alloc_ion(static_cast<size_t>(n_gdn_layers_) *
                                      static_cast<size_t>(gdn_rec_layer_stride_bytes_));
        gdn_conv_ion_.zero();
        gdn_rec_ion_.zero();
    }

    // Activation neuron scratch, dynamic RoPE/mask buffer, logits output buffer
    neuron_layout_ = plan_neuron_layout(
        opts_.prefill_chunk, mc.hidden_size, mc.ffn_size,
        mc.n_heads, mc.n_kv_heads, mc.head_dim,
        has_attn_output_gate_,
        n_gdn_layers_ > 0 ? mc.ssm_group_count : 0u,
        n_gdn_layers_ > 0 ? mc.ssm_time_step_rank : 0u,
        n_gdn_layers_ > 0 ? mc.ssm_state_size : 0u);
    neuron_ion_ = rt_->alloc_ion(neuron_layout_.total_bytes);
    neuron_ion_.zero();
    if (n_gdn_layers_ > 0) {
        std::vector<uint8_t> wy_const_buf;
        fill_gdn_wy_constants(wy_const_buf, kGdnWyChunkSize);
        neuron_ion_.upload(wy_const_buf.data(), wy_const_buf.size(),
                           static_cast<size_t>(neuron_layout_.gdn_wy_const));
    }

    auto max_rm = plan_rope_mask_layout(opts_.prefill_chunk, mc.effective_rotary_dim(), opts_.max_seq);
    max_rope_mask_bytes_ = static_cast<size_t>(max_rm.total_bytes);
    rope_mask_ion_ = rt_->alloc_ion(max_rope_mask_bytes_);
    rope_mask_ion_.zero();

    logits_ion_ = rt_->alloc_ion(static_cast<size_t>(vocab_size_) * 2u);
    logits_ion_.zero();
    logits_bf16_buf_.resize(vocab_size_);

    auto t_up1 = Clock::now();
    load_stats_.upload_ms = ms_since(t_up0, t_up1);

    // 4. JIT & Multi-Layer CMD Patching (OutputHead + Decode kv=64 + Prefill M=chunk kv=64)
    auto t_jit0 = Clock::now();
    {
        OutputHeadConfig hcfg;
        hcfg.hidden_size = mc.hidden_size;
        hcfg.vocab_size = vocab_size_;
        hcfg.lm_head_bits = lm_head_bits_;
        hcfg.group_size = 32;
        hcfg.rms_eps = mc.rms_eps;
        hcfg.tag_input = kTagHeadInput;
        hcfg.offset_input = 0;
        hcfg.tag_norm_tmp = kTagActNeuron;
        hcfg.offset_norm_tmp = neuron_layout_.norm;
        hcfg.tag_head_weights = kTagHeadWeights;
        hcfg.offset_output_norm_w = output_norm_off_;
        hcfg.offset_lm_head_w = lm_head_w_off_;
        hcfg.offset_lm_head_q = lm_head_q_off_;
        hcfg.tag_logits = kTagLogitsOut;
        hcfg.offset_logits = 0;

        head_cmd_raw_ = jit_output_head_4core(hcfg);
        head_cmd_up_ = rt_->upload_cmd_buffer(head_cmd_raw_, 1);
        cached_cmd_ion_bytes_ += uploaded_cmd_ion_size(head_cmd_up_);
    }

    // Pre-build initial Decode (M=1, kv=64) plan and Prefill (M=prefill_chunk, kv_bucket) plan
    get_or_build_decode_plan(64u);
    uint32_t init_pf_kv = (n_gdn_layers_ > 0)
                              ? choose_decode_kv_bucket(opts_.prefill_chunk - 1u, opts_.max_seq)
                              : align_up(opts_.prefill_chunk, 64u);
    get_or_build_prefill_plan(opts_.prefill_chunk, init_pf_kv);

    auto t_jit1 = Clock::now();
    load_stats_.jit_patch_ms = ms_since(t_jit0, t_jit1);
    load_stats_.total_ms = ms_since(t_total0, t_jit1);

    load_stats_.layer_weights_bytes = layers_weights_ion_.size();
    load_stats_.head_weights_bytes = head_weights_ion_.size();
    load_stats_.kv_cache_bytes = kv_k_ion_.size() + kv_v_ion_.size();
    load_stats_.gdn_state_bytes = gdn_conv_ion_.size() + gdn_rec_ion_.size();
    load_stats_.cmd_buffers_bytes = cached_cmd_ion_bytes_;
    load_stats_.scratch_bytes = neuron_ion_.size() + rope_mask_ion_.size() + logits_ion_.size();
    load_stats_.total_static_ion_bytes = current_ion_bytes();
    return true;
}

void GgufJitEngine::reset_kv() {
    cur_pos_ = 0;
    if (n_gdn_layers_ > 0) {
        gdn_conv_ion_.zero();
        gdn_rec_ion_.zero();
    }
}

size_t GgufJitEngine::current_ion_bytes() const {
    return layers_weights_ion_.size() + head_weights_ion_.size() +
           kv_k_ion_.size() + kv_v_ion_.size() +
           gdn_conv_ion_.size() + gdn_rec_ion_.size() +
           neuron_ion_.size() + rope_mask_ion_.size() + logits_ion_.size() +
           cached_cmd_ion_bytes_;
}

const UploadedCmdBuffer& GgufJitEngine::get_or_build_decode_plan(uint32_t kv_bucket) {
    auto it = decode_plans_.find(kv_bucket);
    if (it != decode_plans_.end()) return it->second;

    const auto& mc = gguf_.model_config();
    auto rm_layout = plan_rope_mask_layout(1u, mc.effective_rotary_dim(), kv_bucket);

    // Build only unique templates per LayerQuantSpec (2-4 total even for 32-layer Qwen3.5!)
    std::vector<std::pair<LayerQuantSpec, MultiCoreCmdBuffer>> templates;
    auto find_or_jit_template = [&](const LayerQuantSpec& q) -> const MultiCoreCmdBuffer& {
        for (const auto& kv : templates) {
            if (kv.first == q) return kv.second;
        }
        TransformerLayerConfig lcfg;
        lcfg.M = 1u;
        lcfg.kv_bucket = kv_bucket;
        lcfg.max_seq = opts_.max_seq;
        lcfg.hidden_size = mc.hidden_size;
        lcfg.ffn_size = mc.ffn_size;
        lcfg.n_heads = mc.n_heads;
        lcfg.n_kv_heads = mc.n_kv_heads;
        lcfg.head_dim = mc.head_dim;
        lcfg.rotary_dim = mc.effective_rotary_dim();
        lcfg.rms_eps = mc.rms_eps;
        lcfg.has_qk_norm = has_qk_norm_;
        lcfg.attn_output_gate = has_attn_output_gate_;
        lcfg.is_gdn = q.is_gdn;
        lcfg.gdn_chunkwise_wy = opts_.enable_wy_prefill;
        lcfg.gdn_num_k_heads = mc.ssm_group_count;
        lcfg.gdn_num_v_heads = mc.ssm_time_step_rank;
        lcfg.gdn_head_dim = mc.ssm_state_size;
        lcfg.gdn_conv_kernel = mc.ssm_conv_kernel;
        lcfg.quant = q;
        lcfg.neuron = neuron_layout_;
        lcfg.rope_mask = rm_layout;
        templates.emplace_back(q, jit_transformer_layer_4core(lcfg));
        return templates.back().second;
    };

    // Clone & Patch all layers, then append output_head as the final group!
    std::vector<MultiCoreCmdBuffer> layer_cmds;
    layer_cmds.reserve(mc.n_layers);
    std::vector<const MultiCoreCmdBuffer*> ptrs;
    ptrs.reserve(static_cast<size_t>(mc.n_layers) + 1);

    for (uint32_t l = 0; l < mc.n_layers; ++l) {
        layer_cmds.push_back(find_or_jit_template(layer_quants_[l]));
        if (layer_quants_[l].is_gdn) {
            uint64_t gidx = static_cast<uint64_t>(gdn_layer_index_[l]);
            patch_gdn_layer_cmd_buffer(layer_cmds.back(), layer_offsets_[l],
                                       gidx * gdn_conv_layer_stride_bytes_,
                                       gidx * gdn_rec_layer_stride_bytes_);
        } else {
            uint64_t fidx = static_cast<uint64_t>(fa_layer_index_[l]);
            uint64_t kv_off = fidx * kv_layer_stride_bytes_;
            patch_layer_cmd_buffer(layer_cmds.back(), layer_offsets_[l], kv_off, kv_off);
        }
        ptrs.push_back(&layer_cmds.back());
    }
    ptrs.push_back(&head_cmd_raw_);

    auto up = rt_->upload_cmd_groups(ptrs);
    cached_cmd_ion_bytes_ += uploaded_cmd_ion_size(up);
    auto [ins_it, _] = decode_plans_.emplace(kv_bucket, std::move(up));
    return ins_it->second;
}

const UploadedCmdBuffer& GgufJitEngine::get_or_build_prefill_plan(uint32_t M, uint32_t kv_bucket) {
    uint64_t key = (static_cast<uint64_t>(M) << 32) | kv_bucket;
    const bool is_full_chunk = (M == opts_.prefill_chunk);
    if (is_full_chunk) {
        auto it = prefill_plans_.find(key);
        if (it != prefill_plans_.end()) return it->second;
    } else if (tail_prefill_key_ == key && tail_prefill_plan_.repeat_groups > 0) {
        return tail_prefill_plan_;
    }

    const auto& mc = gguf_.model_config();
    auto rm_layout = plan_rope_mask_layout(M, mc.effective_rotary_dim(), kv_bucket);

    std::vector<std::pair<LayerQuantSpec, MultiCoreCmdBuffer>> templates;
    auto find_or_jit_template = [&](const LayerQuantSpec& q) -> const MultiCoreCmdBuffer& {
        for (const auto& kv : templates) {
            if (kv.first == q) return kv.second;
        }
        TransformerLayerConfig lcfg;
        lcfg.M = M;
        lcfg.kv_bucket = kv_bucket;
        lcfg.max_seq = opts_.max_seq;
        lcfg.hidden_size = mc.hidden_size;
        lcfg.ffn_size = mc.ffn_size;
        lcfg.n_heads = mc.n_heads;
        lcfg.n_kv_heads = mc.n_kv_heads;
        lcfg.head_dim = mc.head_dim;
        lcfg.rotary_dim = mc.effective_rotary_dim();
        lcfg.rms_eps = mc.rms_eps;
        lcfg.has_qk_norm = has_qk_norm_;
        lcfg.attn_output_gate = has_attn_output_gate_;
        lcfg.is_gdn = q.is_gdn;
        lcfg.gdn_chunkwise_wy = opts_.enable_wy_prefill;
        lcfg.gdn_num_k_heads = mc.ssm_group_count;
        lcfg.gdn_num_v_heads = mc.ssm_time_step_rank;
        lcfg.gdn_head_dim = mc.ssm_state_size;
        lcfg.gdn_conv_kernel = mc.ssm_conv_kernel;
        lcfg.quant = q;
        lcfg.neuron = neuron_layout_;
        lcfg.rope_mask = rm_layout;
        templates.emplace_back(q, jit_transformer_layer_4core(lcfg));
        return templates.back().second;
    };

    std::vector<MultiCoreCmdBuffer> layer_cmds;
    layer_cmds.reserve(mc.n_layers);
    std::vector<const MultiCoreCmdBuffer*> ptrs;
    ptrs.reserve(mc.n_layers);

    for (uint32_t l = 0; l < mc.n_layers; ++l) {
        layer_cmds.push_back(find_or_jit_template(layer_quants_[l]));
        if (layer_quants_[l].is_gdn) {
            uint64_t gidx = static_cast<uint64_t>(gdn_layer_index_[l]);
            patch_gdn_layer_cmd_buffer(layer_cmds.back(), layer_offsets_[l],
                                       gidx * gdn_conv_layer_stride_bytes_,
                                       gidx * gdn_rec_layer_stride_bytes_);
        } else {
            uint64_t fidx = static_cast<uint64_t>(fa_layer_index_[l]);
            uint64_t kv_off = fidx * kv_layer_stride_bytes_;
            patch_layer_cmd_buffer(layer_cmds.back(), layer_offsets_[l], kv_off, kv_off);
        }
        ptrs.push_back(&layer_cmds.back());
    }

    auto up = rt_->upload_cmd_groups(ptrs);
    if (is_full_chunk) {
        cached_cmd_ion_bytes_ += uploaded_cmd_ion_size(up);
        auto [ins_it, _] = prefill_plans_.emplace(key, std::move(up));
        return ins_it->second;
    }
    if (tail_prefill_plan_.repeat_groups > 0) {
        cached_cmd_ion_bytes_ -= uploaded_cmd_ion_size(tail_prefill_plan_);
    }
    cached_cmd_ion_bytes_ += uploaded_cmd_ion_size(up);
    tail_prefill_plan_ = std::move(up);
    tail_prefill_key_ = key;
    return tail_prefill_plan_;
}

void GgufJitEngine::embed_tokens_bf16(const std::vector<uint32_t>& tokens,
                                      std::vector<uint16_t>& out) const {
    const auto* emb = gguf_.find_tensor("token_embd.weight");
    if (!emb) throw std::runtime_error("Missing token_embd.weight");
    const uint32_t H = gguf_.model_config().hidden_size;
    size_t bs = 0, ts = 0;
    ggml_type_block_info(emb->type, bs, ts);
    const size_t row_bytes = (static_cast<size_t>(H) / bs) * ts;

    out.resize(tokens.size() * H);
    for (size_t m = 0; m < tokens.size(); ++m) {
        uint32_t tid = tokens[m];
        if (tid >= vocab_size_) {
            throw std::out_of_range("Token ID out of vocabulary range");
        }
        auto row_f32 = dequantize_raw_to_f32(emb->data + static_cast<size_t>(tid) * row_bytes,
                                             H, emb->type);
        uint16_t* dst = out.data() + m * H;
        for (uint32_t d = 0; d < H; ++d) {
            dst[d] = f32_to_bf16(row_f32[d]);
        }
    }
}

void GgufJitEngine::run_standalone_head(uint32_t last_token_index,
                                        std::vector<float>& out_logits) {
    const uint32_t H = gguf_.model_config().hidden_size;
    uint64_t last_tok_addr = neuron_ion_.device_addr() + neuron_layout_.hidden +
                             static_cast<uint64_t>(last_token_index) * H * 2ULL;

    MultiFullnetRequest req;
    req.inputs.push_back({neuron_ion_.device_addr(), make_tagged_addr(kTagActNeuron, 0),
                          static_cast<uint32_t>(neuron_ion_.size())});
    req.inputs.push_back({last_tok_addr, make_tagged_addr(kTagHeadInput, 0), H * 2u});
    req.inputs.push_back({head_weights_ion_.device_addr(), make_tagged_addr(kTagHeadWeights, 0),
                          static_cast<uint32_t>(head_weights_ion_.size())});
    req.outputs.push_back({logits_ion_.device_addr(), make_tagged_addr(kTagLogitsOut, 0),
                           static_cast<uint32_t>(logits_ion_.size())});
    head_cmd_up_.fill_request(req, 1);
    rt_->launch_sync(req);

    logits_ion_.download(logits_bf16_buf_.data(), static_cast<size_t>(vocab_size_) * 2u, 0);
    out_logits.resize(vocab_size_);
    for (uint32_t i = 0; i < vocab_size_; ++i) {
        out_logits[i] = bf16_to_f32(logits_bf16_buf_[i]);
    }
}

std::vector<float> GgufJitEngine::forward_prefill(const std::vector<uint32_t>& tokens,
                                                  uint32_t* out_launches) {
    if (tokens.empty()) {
        throw std::invalid_argument("forward_prefill: tokens cannot be empty");
    }
    if (cur_pos_ + tokens.size() > opts_.max_seq) {
        throw std::runtime_error("Context length exceeds engine max_seq (" +
                                 std::to_string(opts_.max_seq) + ")");
    }

    const auto& mc = gguf_.model_config();
    const uint32_t D = mc.head_dim;
    uint32_t launches = 0;

    // Special case: single-token prompt goes straight through fused 29-group Decode path (1 launch!)
    if (tokens.size() == 1) {
        if (out_launches) *out_launches = 1;
        return forward_decode(tokens[0]);
    }

    size_t offset = 0;
    uint32_t last_chunk_m = 0;
    while (offset < tokens.size()) {
        uint32_t cm = static_cast<uint32_t>(
            std::min<size_t>(opts_.prefill_chunk, tokens.size() - offset));
        uint32_t kv_bucket = (n_gdn_layers_ > 0)
                                 ? choose_decode_kv_bucket(cur_pos_ + cm - 1u, opts_.max_seq)
                                 : align_up(cur_pos_ + cm, 64u);
        if (kv_bucket > opts_.max_seq) kv_bucket = opts_.max_seq;

        std::vector<uint32_t> chunk_toks(tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                                         tokens.begin() + static_cast<std::ptrdiff_t>(offset + cm));
        embed_tokens_bf16(chunk_toks, embed_bf16_buf_);
        neuron_ion_.upload(embed_bf16_buf_.data(), embed_bf16_buf_.size() * 2u,
                           static_cast<size_t>(neuron_layout_.hidden));

        auto rm_layout = plan_rope_mask_layout(cm, mc.effective_rotary_dim(), kv_bucket);
        fill_rope_and_mask_buffer(rope_host_buf_, rm_layout, cur_pos_, cm,
                                  mc.effective_rotary_dim(), kv_bucket, mc.rope_theta);
        rope_mask_ion_.upload(rope_host_buf_.data(), rope_host_buf_.size(), 0);

        const auto& plan = get_or_build_prefill_plan(cm, kv_bucket);
        uint64_t kv_write_shift = static_cast<uint64_t>(cur_pos_) * D * 2ULL;

        MultiFullnetRequest req;
        req.inputs.push_back({neuron_ion_.device_addr(), make_tagged_addr(kTagActNeuron, 0),
                              static_cast<uint32_t>(neuron_ion_.size())});
        req.inputs.push_back({kv_k_ion_.device_addr(), make_tagged_addr(kTagKvKRead, 0),
                              static_cast<uint32_t>(kv_k_ion_.size())});
        req.inputs.push_back({kv_v_ion_.device_addr(), make_tagged_addr(kTagKvVRead, 0),
                              static_cast<uint32_t>(kv_v_ion_.size())});
        req.inputs.push_back({kv_k_ion_.device_addr() + kv_write_shift,
                              make_tagged_addr(kTagKvKWrite, 0),
                              static_cast<uint32_t>(kv_k_ion_.size() - kv_write_shift)});
        req.inputs.push_back({kv_v_ion_.device_addr() + kv_write_shift,
                              make_tagged_addr(kTagKvVWrite, 0),
                              static_cast<uint32_t>(kv_v_ion_.size() - kv_write_shift)});
        req.inputs.push_back({layers_weights_ion_.device_addr(),
                              make_tagged_addr(kTagLayerWeights, 0),
                              static_cast<uint32_t>(layers_weights_ion_.size())});
        req.inputs.push_back({rope_mask_ion_.device_addr(), make_tagged_addr(kTagRopeMask, 0),
                              static_cast<uint32_t>(rope_mask_ion_.size())});
        if (n_gdn_layers_ > 0) {
            req.inputs.push_back({gdn_conv_ion_.device_addr(), make_tagged_addr(kTagGdnConvState, 0),
                                  static_cast<uint32_t>(gdn_conv_ion_.size())});
            req.inputs.push_back({gdn_rec_ion_.device_addr(), make_tagged_addr(kTagGdnRecState, 0),
                                  static_cast<uint32_t>(gdn_rec_ion_.size())});
        }
        plan.fill_request(req);
        rt_->launch_sync(req);
        launches++;

        cur_pos_ += cm;
        offset += cm;
        last_chunk_m = cm;
    }

    // Run standalone output_norm + lm_head on the last token of the prompt
    std::vector<float> logits;
    run_standalone_head(last_chunk_m - 1u, logits);
    launches++;

    if (out_launches) *out_launches = launches;
    return logits;
}

double GgufJitEngine::eval_ppl_tokens(const std::vector<uint32_t>& tokens,
                                      double* out_mean_nll,
                                      size_t* out_steps) {
    if (tokens.size() < 2) {
        throw std::invalid_argument("eval_ppl_tokens requires at least 2 tokens");
    }
    const size_t n_steps = tokens.size() - 1;
    if (n_steps > opts_.max_seq) {
        throw std::runtime_error("eval_ppl_tokens sequence exceeds engine max_seq (" +
                                 std::to_string(opts_.max_seq) + ")");
    }

    reset_kv();
    const auto& mc = gguf_.model_config();
    const uint32_t D = mc.head_dim;

    double nll_sum = 0.0;
    std::vector<float> logits;
    size_t offset = 0;
    while (offset < n_steps) {
        uint32_t cm = static_cast<uint32_t>(
            std::min<size_t>(opts_.prefill_chunk, n_steps - offset));
        uint32_t kv_bucket = (n_gdn_layers_ > 0)
                                 ? choose_decode_kv_bucket(cur_pos_ + cm - 1u, opts_.max_seq)
                                 : align_up(cur_pos_ + cm, 64u);
        if (kv_bucket > opts_.max_seq) kv_bucket = opts_.max_seq;

        std::vector<uint32_t> chunk_toks(tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                                         tokens.begin() + static_cast<std::ptrdiff_t>(offset + cm));
        embed_tokens_bf16(chunk_toks, embed_bf16_buf_);
        neuron_ion_.upload(embed_bf16_buf_.data(), embed_bf16_buf_.size() * 2u,
                           static_cast<size_t>(neuron_layout_.hidden));

        auto rm_layout = plan_rope_mask_layout(cm, mc.effective_rotary_dim(), kv_bucket);
        fill_rope_and_mask_buffer(rope_host_buf_, rm_layout, cur_pos_, cm,
                                  mc.effective_rotary_dim(), kv_bucket, mc.rope_theta);
        rope_mask_ion_.upload(rope_host_buf_.data(), rope_host_buf_.size(), 0);

        const auto& plan = get_or_build_prefill_plan(cm, kv_bucket);
        uint64_t kv_write_shift = static_cast<uint64_t>(cur_pos_) * D * 2ULL;

        MultiFullnetRequest req;
        req.inputs.push_back({neuron_ion_.device_addr(), make_tagged_addr(kTagActNeuron, 0),
                              static_cast<uint32_t>(neuron_ion_.size())});
        req.inputs.push_back({kv_k_ion_.device_addr(), make_tagged_addr(kTagKvKRead, 0),
                              static_cast<uint32_t>(kv_k_ion_.size())});
        req.inputs.push_back({kv_v_ion_.device_addr(), make_tagged_addr(kTagKvVRead, 0),
                              static_cast<uint32_t>(kv_v_ion_.size())});
        req.inputs.push_back({kv_k_ion_.device_addr() + kv_write_shift,
                              make_tagged_addr(kTagKvKWrite, 0),
                              static_cast<uint32_t>(kv_k_ion_.size() - kv_write_shift)});
        req.inputs.push_back({kv_v_ion_.device_addr() + kv_write_shift,
                              make_tagged_addr(kTagKvVWrite, 0),
                              static_cast<uint32_t>(kv_v_ion_.size() - kv_write_shift)});
        req.inputs.push_back({layers_weights_ion_.device_addr(),
                              make_tagged_addr(kTagLayerWeights, 0),
                              static_cast<uint32_t>(layers_weights_ion_.size())});
        req.inputs.push_back({rope_mask_ion_.device_addr(), make_tagged_addr(kTagRopeMask, 0),
                              static_cast<uint32_t>(rope_mask_ion_.size())});
        if (n_gdn_layers_ > 0) {
            req.inputs.push_back({gdn_conv_ion_.device_addr(), make_tagged_addr(kTagGdnConvState, 0),
                                  static_cast<uint32_t>(gdn_conv_ion_.size())});
            req.inputs.push_back({gdn_rec_ion_.device_addr(), make_tagged_addr(kTagGdnRecState, 0),
                                  static_cast<uint32_t>(gdn_rec_ion_.size())});
        }
        plan.fill_request(req);
        rt_->launch_sync(req);

        for (uint32_t i = 0; i < cm; ++i) {
            run_standalone_head(i, logits);
            uint32_t target = tokens[offset + i + 1];
            double max_v = -std::numeric_limits<double>::infinity();
            for (float v : logits) {
                if (static_cast<double>(v) > max_v) max_v = static_cast<double>(v);
            }
            double sum_exp = 0.0;
            for (float v : logits) {
                sum_exp += std::exp(static_cast<double>(v) - max_v);
            }
            double log_z = max_v + std::log(sum_exp);
            nll_sum += (log_z - static_cast<double>(logits[target]));
        }

        cur_pos_ += cm;
        offset += cm;
    }

    double mean_nll = nll_sum / static_cast<double>(n_steps);
    if (out_mean_nll) *out_mean_nll = mean_nll;
    if (out_steps) *out_steps = n_steps;
    return std::exp(mean_nll);
}

uint32_t GgufJitEngine::sample_bf16_greedy(const uint16_t* logits_bf16, size_t vocab_size) {
    if (vocab_size == 0) return 0;

    auto bf16_key = [](uint16_t b) -> int16_t {
        if ((b & 0x7FFFu) > 0x7F80u) return std::numeric_limits<int16_t>::min(); // NaN -> -32768
        if (b == 0x8000u) return 0; // -0.0 == +0.0
        uint16_t k = (b & 0x8000u) ? static_cast<uint16_t>(b ^ 0x7FFFu) : b;
        return static_cast<int16_t>(k);
    };

#ifdef __aarch64__
    int16x8_t vmax = vdupq_n_s16(std::numeric_limits<int16_t>::min());
    const uint16x8_t mask_mag = vdupq_n_u16(0x7FFFu);
    const uint16x8_t inf_mag = vdupq_n_u16(0x7F80u);
    const uint16x8_t neg_zero = vdupq_n_u16(0x8000u);
    const uint16x8_t zero_u = vdupq_n_u16(0u);
    const int16x8_t zero_s = vdupq_n_s16(0);

    size_t i = 0;
    for (; i + 8 <= vocab_size; i += 8) {
        uint16x8_t v = vld1q_u16(logits_bf16 + i);
        uint16x8_t is_nz = vceqq_u16(v, neg_zero);
        v = vbslq_u16(is_nz, zero_u, v);
        uint16x8_t mag = vandq_u16(v, mask_mag);
        uint16x8_t is_nan = vcgtq_u16(mag, inf_mag);
        uint16x8_t is_neg = vcltq_s16(vreinterpretq_s16_u16(v), zero_s);
        uint16x8_t ku = veorq_u16(v, vandq_u16(is_neg, mask_mag));
        int16x8_t ks = vreinterpretq_s16_u16(vbslq_u16(is_nan, neg_zero, ku));
        vmax = vmaxq_s16(vmax, ks);
    }
    int16_t best_k = vmaxvq_s16(vmax);
    for (; i < vocab_size; ++i) {
        int16_t k = bf16_key(logits_bf16[i]);
        if (k > best_k) best_k = k;
    }
    const int16x8_t vbest = vdupq_n_s16(best_k);
    size_t j = 0;
    for (; j + 8 <= vocab_size; j += 8) {
        uint16x8_t v = vld1q_u16(logits_bf16 + j);
        uint16x8_t is_nz = vceqq_u16(v, neg_zero);
        v = vbslq_u16(is_nz, zero_u, v);
        uint16x8_t mag = vandq_u16(v, mask_mag);
        uint16x8_t is_nan = vcgtq_u16(mag, inf_mag);
        uint16x8_t is_neg = vcltq_s16(vreinterpretq_s16_u16(v), zero_s);
        uint16x8_t ku = veorq_u16(v, vandq_u16(is_neg, mask_mag));
        int16x8_t ks = vreinterpretq_s16_u16(vbslq_u16(is_nan, neg_zero, ku));
        uint16x8_t eq = vceqq_s16(ks, vbest);
        if (vmaxvq_u16(eq) != 0) {
            for (size_t lane = 0; lane < 8; ++lane) {
                if (bf16_key(logits_bf16[j + lane]) == best_k) {
                    return static_cast<uint32_t>(j + lane);
                }
            }
        }
    }
    for (; j < vocab_size; ++j) {
        if (bf16_key(logits_bf16[j]) == best_k) return static_cast<uint32_t>(j);
    }
    return 0;
#else
    uint32_t best_id = 0;
    int16_t best_k = bf16_key(logits_bf16[0]);
    for (size_t i = 1; i < vocab_size; ++i) {
        int16_t k = bf16_key(logits_bf16[i]);
        if (k > best_k) {
            best_k = k;
            best_id = static_cast<uint32_t>(i);
        }
    }
    return best_id;
#endif
}

std::vector<float> GgufJitEngine::forward_decode(uint32_t token_id,
                                                 double* out_host_prep_ms,
                                                 double* out_npu_ms,
                                                 double* out_d2s_ms) {
    if (cur_pos_ >= opts_.max_seq) {
        throw std::runtime_error("Decode position reached engine max_seq (" +
                                 std::to_string(opts_.max_seq) + ")");
    }

    auto t0 = Clock::now();
    const auto& mc = gguf_.model_config();
    const uint32_t D = mc.head_dim;
    const uint32_t kv_bucket = choose_decode_kv_bucket(cur_pos_, opts_.max_seq);

    // 1. Embed token -> neuron_ion_.hidden
    embed_tokens_bf16({token_id}, embed_bf16_buf_);
    neuron_ion_.upload(embed_bf16_buf_.data(), embed_bf16_buf_.size() * 2u,
                       static_cast<size_t>(neuron_layout_.hidden));

    // 2. Fill dynamic RoPE cos/sin + decode mask
    auto rm_layout = plan_rope_mask_layout(1u, mc.effective_rotary_dim(), kv_bucket);
    fill_rope_and_mask_buffer(rope_host_buf_, rm_layout, cur_pos_, 1u,
                              mc.effective_rotary_dim(), kv_bucket, mc.rope_theta);
    rope_mask_ion_.upload(rope_host_buf_.data(), rope_host_buf_.size(), 0);

    // 3. Get cached single-launch plan (all layers + output_norm + lm_head in 1 launch!)
    const auto& plan = get_or_build_decode_plan(kv_bucket);
    uint64_t kv_write_shift = static_cast<uint64_t>(cur_pos_) * D * 2ULL;

    MultiFullnetRequest req;
    req.inputs.push_back({neuron_ion_.device_addr(), make_tagged_addr(kTagActNeuron, 0),
                          static_cast<uint32_t>(neuron_ion_.size())});
    req.inputs.push_back({kv_k_ion_.device_addr(), make_tagged_addr(kTagKvKRead, 0),
                          static_cast<uint32_t>(kv_k_ion_.size())});
    req.inputs.push_back({kv_v_ion_.device_addr(), make_tagged_addr(kTagKvVRead, 0),
                          static_cast<uint32_t>(kv_v_ion_.size())});
    req.inputs.push_back({kv_k_ion_.device_addr() + kv_write_shift,
                          make_tagged_addr(kTagKvKWrite, 0),
                          static_cast<uint32_t>(kv_k_ion_.size() - kv_write_shift)});
    req.inputs.push_back({kv_v_ion_.device_addr() + kv_write_shift,
                          make_tagged_addr(kTagKvVWrite, 0),
                          static_cast<uint32_t>(kv_v_ion_.size() - kv_write_shift)});
    req.inputs.push_back({layers_weights_ion_.device_addr(),
                          make_tagged_addr(kTagLayerWeights, 0),
                          static_cast<uint32_t>(layers_weights_ion_.size())});
    req.inputs.push_back({rope_mask_ion_.device_addr(), make_tagged_addr(kTagRopeMask, 0),
                          static_cast<uint32_t>(rope_mask_ion_.size())});
    req.inputs.push_back({head_weights_ion_.device_addr(), make_tagged_addr(kTagHeadWeights, 0),
                          static_cast<uint32_t>(head_weights_ion_.size())});
    req.inputs.push_back({neuron_ion_.device_addr() + neuron_layout_.hidden,
                          make_tagged_addr(kTagHeadInput, 0),
                          mc.hidden_size * 2u});
    if (n_gdn_layers_ > 0) {
        req.inputs.push_back({gdn_conv_ion_.device_addr(), make_tagged_addr(kTagGdnConvState, 0),
                              static_cast<uint32_t>(gdn_conv_ion_.size())});
        req.inputs.push_back({gdn_rec_ion_.device_addr(), make_tagged_addr(kTagGdnRecState, 0),
                              static_cast<uint32_t>(gdn_rec_ion_.size())});
    }
    req.outputs.push_back({logits_ion_.device_addr(), make_tagged_addr(kTagLogitsOut, 0),
                           static_cast<uint32_t>(logits_ion_.size())});
    plan.fill_request(req);

    auto t1 = Clock::now();
    rt_->launch_sync(req);
    auto t2 = Clock::now();

    logits_ion_.download(logits_bf16_buf_.data(), static_cast<size_t>(vocab_size_) * 2u, 0);
    std::vector<float> logits(vocab_size_);
    for (uint32_t i = 0; i < vocab_size_; ++i) {
        logits[i] = bf16_to_f32(logits_bf16_buf_[i]);
    }
    auto t3 = Clock::now();

    cur_pos_ += 1u;

    if (out_host_prep_ms) *out_host_prep_ms = ms_since(t0, t1);
    if (out_npu_ms) *out_npu_ms = ms_since(t1, t2);
    if (out_d2s_ms) *out_d2s_ms = ms_since(t2, t3);
    return logits;
}

uint32_t GgufJitEngine::forward_decode_greedy(uint32_t token_id,
                                              double* out_host_prep_ms,
                                              double* out_npu_ms,
                                              double* out_d2s_sample_ms) {
    if (cur_pos_ >= opts_.max_seq) {
        throw std::runtime_error("Decode position reached engine max_seq (" +
                                 std::to_string(opts_.max_seq) + ")");
    }

    auto t0 = Clock::now();
    const auto& mc = gguf_.model_config();
    const uint32_t D = mc.head_dim;
    const uint32_t kv_bucket = choose_decode_kv_bucket(cur_pos_, opts_.max_seq);

    embed_tokens_bf16({token_id}, embed_bf16_buf_);
    neuron_ion_.upload(embed_bf16_buf_.data(), embed_bf16_buf_.size() * 2u,
                       static_cast<size_t>(neuron_layout_.hidden));

    auto rm_layout = plan_rope_mask_layout(1u, mc.effective_rotary_dim(), kv_bucket);
    fill_rope_and_mask_buffer(rope_host_buf_, rm_layout, cur_pos_, 1u,
                              mc.effective_rotary_dim(), kv_bucket, mc.rope_theta);
    rope_mask_ion_.upload(rope_host_buf_.data(), rope_host_buf_.size(), 0);

    const auto& plan = get_or_build_decode_plan(kv_bucket);
    uint64_t kv_write_shift = static_cast<uint64_t>(cur_pos_) * D * 2ULL;

    MultiFullnetRequest req;
    req.inputs.push_back({neuron_ion_.device_addr(), make_tagged_addr(kTagActNeuron, 0),
                          static_cast<uint32_t>(neuron_ion_.size())});
    req.inputs.push_back({kv_k_ion_.device_addr(), make_tagged_addr(kTagKvKRead, 0),
                          static_cast<uint32_t>(kv_k_ion_.size())});
    req.inputs.push_back({kv_v_ion_.device_addr(), make_tagged_addr(kTagKvVRead, 0),
                          static_cast<uint32_t>(kv_v_ion_.size())});
    req.inputs.push_back({kv_k_ion_.device_addr() + kv_write_shift,
                          make_tagged_addr(kTagKvKWrite, 0),
                          static_cast<uint32_t>(kv_k_ion_.size() - kv_write_shift)});
    req.inputs.push_back({kv_v_ion_.device_addr() + kv_write_shift,
                          make_tagged_addr(kTagKvVWrite, 0),
                          static_cast<uint32_t>(kv_v_ion_.size() - kv_write_shift)});
    req.inputs.push_back({layers_weights_ion_.device_addr(),
                          make_tagged_addr(kTagLayerWeights, 0),
                          static_cast<uint32_t>(layers_weights_ion_.size())});
    req.inputs.push_back({rope_mask_ion_.device_addr(), make_tagged_addr(kTagRopeMask, 0),
                          static_cast<uint32_t>(rope_mask_ion_.size())});
    req.inputs.push_back({head_weights_ion_.device_addr(), make_tagged_addr(kTagHeadWeights, 0),
                          static_cast<uint32_t>(head_weights_ion_.size())});
    req.inputs.push_back({neuron_ion_.device_addr() + neuron_layout_.hidden,
                          make_tagged_addr(kTagHeadInput, 0),
                          mc.hidden_size * 2u});
    if (n_gdn_layers_ > 0) {
        req.inputs.push_back({gdn_conv_ion_.device_addr(), make_tagged_addr(kTagGdnConvState, 0),
                              static_cast<uint32_t>(gdn_conv_ion_.size())});
        req.inputs.push_back({gdn_rec_ion_.device_addr(), make_tagged_addr(kTagGdnRecState, 0),
                              static_cast<uint32_t>(gdn_rec_ion_.size())});
    }
    req.outputs.push_back({logits_ion_.device_addr(), make_tagged_addr(kTagLogitsOut, 0),
                           static_cast<uint32_t>(logits_ion_.size())});
    plan.fill_request(req);

    auto t1 = Clock::now();
    rt_->launch_sync(req);
    auto t2 = Clock::now();

    logits_ion_.download(logits_bf16_buf_.data(), static_cast<size_t>(vocab_size_) * 2u, 0);
    uint32_t next_tok = sample_bf16_greedy(logits_bf16_buf_.data(), vocab_size_);
    auto t3 = Clock::now();

    cur_pos_ += 1u;

    if (out_host_prep_ms) *out_host_prep_ms = ms_since(t0, t1);
    if (out_npu_ms) *out_npu_ms = ms_since(t1, t2);
    if (out_d2s_sample_ms) *out_d2s_sample_ms = ms_since(t2, t3);
    return next_tok;
}

uint32_t GgufJitEngine::sample_token(const std::vector<float>& logits,
                                     const SamplingParams& params,
                                     uint64_t& rng_state) {
    if (logits.empty()) return 0;

    // Greedy argmax
    if (params.temperature <= 0.0f) {
        uint32_t best_id = 0;
        float best_val = logits[0];
        for (uint32_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    // Temperature + Top-p nucleus sampling
    const float inv_t = 1.0f / params.temperature;
    float max_l = *std::max_element(logits.begin(), logits.end());

    // Keep top-256 candidates before sorting for fast O(V) sampling
    struct Cand { uint32_t id; float p; };
    std::vector<Cand> cands;
    cands.reserve(logits.size());
    double sum_p = 0.0;
    for (uint32_t i = 0; i < logits.size(); ++i) {
        float diff = (logits[i] - max_l) * inv_t;
        if (diff > -20.0f) {
            float p = std::exp(diff);
            cands.push_back({i, p});
            sum_p += p;
        }
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.p > b.p; });

    double cutoff = sum_p * std::max(0.01f, std::min(1.0f, params.top_p));
    double cum = 0.0;
    size_t keep = 0;
    for (; keep < cands.size(); ++keep) {
        cum += cands[keep].p;
        if (cum >= cutoff) {
            keep++;
            break;
        }
    }
    if (keep == 0) keep = 1;

    double r = (static_cast<double>(xorshift64(rng_state) >> 11) /
                static_cast<double>(1ULL << 53)) * cum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += cands[i].p;
        if (acc >= r) return cands[i].id;
    }
    return cands[0].id;
}

GenerationResult GgufJitEngine::generate_tokens(
    const std::vector<uint32_t>& prompt_tokens,
    uint32_t max_new_tokens,
    const SamplingParams& sampling,
    std::function<void(uint32_t, const std::string&)> on_token) {
    GenerationResult res;
    res.prompt_tokens = prompt_tokens;
    res.finish_reason = "length";
    res.decode_launches_per_tok = 1;

    uint64_t rng = sampling.seed ? sampling.seed : 42ULL;

    auto tp0 = Clock::now();
    auto logits = forward_prefill(prompt_tokens, &res.total_prefill_launches);
    uint32_t next_tok = sample_token(logits, sampling, rng);
    auto tp1 = Clock::now();

    res.prefill_ms = ms_since(tp0, tp1);
    res.ttft_ms = res.prefill_ms;

    if (max_new_tokens == 0) return res;

    if (tokenizer_.is_eos(next_tok)) {
        res.finish_reason = "stop";
        return res;
    }
    res.generated_tokens.push_back(next_tok);
    std::string piece = tokenizer_.decode_token(next_tok, /*skip_special=*/true);
    res.text += piece;
    if (on_token) on_token(next_tok, piece);

    auto td0 = Clock::now();
    for (uint32_t step = 1; step < max_new_tokens; ++step) {
        if (cur_pos_ >= opts_.max_seq) {
            res.finish_reason = "length";
            break;
        }
        double hp = 0.0, npu = 0.0, d2s = 0.0;
        if (sampling.temperature <= 0.0f) {
            next_tok = forward_decode_greedy(next_tok, &hp, &npu, &d2s);
            res.decode_host_prep_ms += hp;
            res.decode_npu_ms += npu;
            res.decode_logits_sample_ms += d2s;
        } else {
            logits = forward_decode(next_tok, &hp, &npu, &d2s);
            auto ts0 = Clock::now();
            next_tok = sample_token(logits, sampling, rng);
            auto ts1 = Clock::now();
            res.decode_host_prep_ms += hp;
            res.decode_npu_ms += npu;
            res.decode_logits_sample_ms += d2s + ms_since(ts0, ts1);
        }

        if (tokenizer_.is_eos(next_tok)) {
            res.finish_reason = "stop";
            break;
        }
        res.generated_tokens.push_back(next_tok);
        piece = tokenizer_.decode_token(next_tok, /*skip_special=*/true);
        res.text += piece;
        if (on_token) on_token(next_tok, piece);
    }
    auto td1 = Clock::now();
    res.decode_total_ms = ms_since(td0, td1);
    return res;
}

} // namespace cv84x6
