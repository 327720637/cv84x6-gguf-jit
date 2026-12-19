#include "cv84x6/engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>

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

PackedLayerStage repack_single_layer(const GgufFile& gguf, uint32_t layer_idx) {
    PackedLayerStage out;
    const std::string pfx = "blk." + std::to_string(layer_idx) + ".";
    out.blob.reserve(16 * 1024 * 1024);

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
        auto dq = repack_tensor_to_dq2(*t);
        bits_out = dq.weight_bits;
        out.quant.group_size = dq.group_size;
        w_off = append_aligned(dq.weights.data(), dq.weights.size());
        q_off = append_aligned(dq.scale_zp.data(), dq.scale_zp.size() * sizeof(uint32_t));
    };

    out.rel_offsets.attn_norm_w = pack_norm(pfx + "attn_norm.weight");
    pack_lin(pfx + "attn_q.weight", out.quant.q_bits, out.rel_offsets.q_w, out.rel_offsets.q_q);
    pack_lin(pfx + "attn_k.weight", out.quant.k_bits, out.rel_offsets.k_w, out.rel_offsets.k_q);
    pack_lin(pfx + "attn_v.weight", out.quant.v_bits, out.rel_offsets.v_w, out.rel_offsets.v_q);
    if (gguf.find_tensor(pfx + "attn_q_norm.weight")) {
        out.rel_offsets.q_norm_w = pack_norm(pfx + "attn_q_norm.weight");
        out.rel_offsets.k_norm_w = pack_norm(pfx + "attn_k_norm.weight");
    }
    pack_lin(pfx + "attn_output.weight", out.quant.o_bits, out.rel_offsets.o_w, out.rel_offsets.o_q);
    out.rel_offsets.ffn_norm_w = pack_norm(pfx + "ffn_norm.weight");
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
    if (opts_.prefill_chunk == 0) opts_.prefill_chunk = 64u;
    int nt = opts_.num_threads;
    if (nt <= 0) {
        nt = static_cast<int>(std::thread::hardware_concurrency());
        if (nt <= 0) nt = 8;
    }

    decode_plans_.clear();
    prefill_plans_.clear();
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

    // Pre-allocate lm_head output arrays so worker slices write directly with zero extra copy
    const uint32_t lm_N = static_cast<uint32_t>(lm_tensor->shape[0]);
    const uint32_t lm_K = static_cast<uint32_t>(lm_tensor->shape[1]);
    size_t lm_bs = 0, lm_ts = 0;
    ggml_type_block_info(lm_tensor->type, lm_bs, lm_ts);
    const size_t lm_raw_row_bytes = (static_cast<size_t>(lm_K) / lm_bs) * lm_ts;
    const bool lm_is_w4 = (lm_tensor->type == GgmlType::Q4_K ||
                           lm_tensor->type == GgmlType::Q4_0 ||
                           lm_tensor->type == GgmlType::Q4_1);
    lm_head_packed.N = lm_N;
    lm_head_packed.K = lm_K;
    lm_head_packed.group_size = 32;
    lm_head_packed.weight_bits = lm_is_w4 ? 4u : 8u;
    lm_head_packed.weight_signed = false;
    const size_t lm_kb = lm_head_packed.k_bytes();
    const size_t lm_ng = lm_head_packed.num_groups();
    lm_head_packed.weights.resize(static_cast<size_t>(lm_N) * lm_kb);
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
                        layer_stages[tid] = repack_single_layer(gguf_, static_cast<uint32_t>(tid));
                    } else if (tid < static_cast<size_t>(mc.n_layers) + kLmSlices) {
                        uint32_t s = static_cast<uint32_t>(tid - mc.n_layers);
                        uint32_t chunk = div_up(lm_N, kLmSlices);
                        uint32_t r0 = s * chunk;
                        uint32_t r1 = std::min(lm_N, r0 + chunk);
                        if (r0 < r1) {
                            GgufTensorInfo slice = *lm_tensor;
                            slice.shape = {r1 - r0, lm_K};
                            slice.data = lm_tensor->data + static_cast<size_t>(r0) * lm_raw_row_bytes;
                            auto part = repack_tensor_to_dq2(slice);
                            std::memcpy(lm_head_packed.weights.data() + static_cast<size_t>(r0) * lm_kb,
                                        part.weights.data(), part.weights.size());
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

    // Persistent KV Cache ION: [n_layers, n_kv_heads, max_seq, head_dim] BF16
    kv_layer_stride_bytes_ = static_cast<uint64_t>(mc.n_kv_heads) * opts_.max_seq * mc.head_dim * 2ULL;
    size_t kv_half_bytes = static_cast<size_t>(mc.n_layers) * static_cast<size_t>(kv_layer_stride_bytes_);
    kv_k_ion_ = rt_->alloc_ion(kv_half_bytes);
    kv_v_ion_ = rt_->alloc_ion(kv_half_bytes);

    // Activation neuron scratch, dynamic RoPE/mask buffer, logits output buffer
    neuron_layout_ = plan_neuron_layout(opts_.prefill_chunk, mc.hidden_size, mc.ffn_size,
                                        mc.n_heads, mc.n_kv_heads, mc.head_dim);
    neuron_ion_ = rt_->alloc_ion(neuron_layout_.total_bytes);

    auto max_rm = plan_rope_mask_layout(opts_.prefill_chunk, mc.head_dim, opts_.max_seq);
    max_rope_mask_bytes_ = static_cast<size_t>(max_rm.total_bytes);
    rope_mask_ion_ = rt_->alloc_ion(max_rope_mask_bytes_);

    logits_ion_ = rt_->alloc_ion(static_cast<size_t>(vocab_size_) * 2u);
    logits_bf16_buf_.resize(vocab_size_);

    auto t_up1 = Clock::now();
    load_stats_.upload_ms = ms_since(t_up0, t_up1);

    // 4. JIT & 28-layer CMD Patching (OutputHead + Decode kv=64 29-group + Prefill M=64 kv=64 28-group)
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

    // Pre-build initial Decode (M=1, kv=64) 29-group plan and Prefill (M=prefill_chunk, kv=64) 28-group plan
    get_or_build_decode_plan(64u);
    get_or_build_prefill_plan(opts_.prefill_chunk, 64u);

    auto t_jit1 = Clock::now();
    load_stats_.jit_patch_ms = ms_since(t_jit0, t_jit1);
    load_stats_.total_ms = ms_since(t_total0, t_jit1);

    load_stats_.layer_weights_bytes = layers_weights_ion_.size();
    load_stats_.head_weights_bytes = head_weights_ion_.size();
    load_stats_.kv_cache_bytes = kv_k_ion_.size() + kv_v_ion_.size();
    load_stats_.cmd_buffers_bytes = cached_cmd_ion_bytes_;
    load_stats_.scratch_bytes = neuron_ion_.size() + rope_mask_ion_.size() + logits_ion_.size();
    load_stats_.total_static_ion_bytes = current_ion_bytes();
    return true;
}

void GgufJitEngine::reset_kv() {
    cur_pos_ = 0;
}

size_t GgufJitEngine::current_ion_bytes() const {
    return layers_weights_ion_.size() + head_weights_ion_.size() +
           kv_k_ion_.size() + kv_v_ion_.size() +
           neuron_ion_.size() + rope_mask_ion_.size() + logits_ion_.size() +
           cached_cmd_ion_bytes_;
}

const UploadedCmdBuffer& GgufJitEngine::get_or_build_decode_plan(uint32_t kv_bucket) {
    auto it = decode_plans_.find(kv_bucket);
    if (it != decode_plans_.end()) return it->second;

    const auto& mc = gguf_.model_config();
    const bool has_qk_norm = (gguf_.find_tensor("blk.0.attn_q_norm.weight") != nullptr);
    auto rm_layout = plan_rope_mask_layout(1u, mc.head_dim, kv_bucket);

    // Build only unique templates per LayerQuantSpec (only 2 for Qwen3-0.6B-Q4_K_M!)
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
        lcfg.rms_eps = mc.rms_eps;
        lcfg.has_qk_norm = has_qk_norm;
        lcfg.quant = q;
        lcfg.neuron = neuron_layout_;
        lcfg.rope_mask = rm_layout;
        templates.emplace_back(q, jit_transformer_layer_4core(lcfg));
        return templates.back().second;
    };

    // Clone & Patch all 28 layers, then append output_head as the 29th group!
    std::vector<MultiCoreCmdBuffer> layer_cmds;
    layer_cmds.reserve(mc.n_layers);
    std::vector<const MultiCoreCmdBuffer*> ptrs;
    ptrs.reserve(static_cast<size_t>(mc.n_layers) + 1);

    for (uint32_t l = 0; l < mc.n_layers; ++l) {
        layer_cmds.push_back(find_or_jit_template(layer_quants_[l]));
        uint64_t kv_off = static_cast<uint64_t>(l) * kv_layer_stride_bytes_;
        patch_layer_cmd_buffer(layer_cmds.back(), layer_offsets_[l], kv_off, kv_off);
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
    auto it = prefill_plans_.find(key);
    if (it != prefill_plans_.end()) return it->second;

    const auto& mc = gguf_.model_config();
    const bool has_qk_norm = (gguf_.find_tensor("blk.0.attn_q_norm.weight") != nullptr);
    auto rm_layout = plan_rope_mask_layout(M, mc.head_dim, kv_bucket);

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
        lcfg.rms_eps = mc.rms_eps;
        lcfg.has_qk_norm = has_qk_norm;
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
        uint64_t kv_off = static_cast<uint64_t>(l) * kv_layer_stride_bytes_;
        patch_layer_cmd_buffer(layer_cmds.back(), layer_offsets_[l], kv_off, kv_off);
        ptrs.push_back(&layer_cmds.back());
    }

    auto up = rt_->upload_cmd_groups(ptrs);
    cached_cmd_ion_bytes_ += uploaded_cmd_ion_size(up);
    auto [ins_it, _] = prefill_plans_.emplace(key, std::move(up));
    return ins_it->second;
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
        uint32_t kv_bucket = align_up(cur_pos_ + cm, 64u);
        if (kv_bucket > opts_.max_seq) kv_bucket = opts_.max_seq;

        std::vector<uint32_t> chunk_toks(tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                                         tokens.begin() + static_cast<std::ptrdiff_t>(offset + cm));
        embed_tokens_bf16(chunk_toks, embed_bf16_buf_);
        neuron_ion_.upload(embed_bf16_buf_.data(), embed_bf16_buf_.size() * 2u,
                           static_cast<size_t>(neuron_layout_.hidden));

        auto rm_layout = plan_rope_mask_layout(cm, D, kv_bucket);
        fill_rope_and_mask_buffer(rope_host_buf_, rm_layout, cur_pos_, cm, D, kv_bucket,
                                  mc.rope_theta);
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

    // 1. Embed token -> neuron_ion_.hidden (2 KiB)
    embed_tokens_bf16({token_id}, embed_bf16_buf_);
    neuron_ion_.upload(embed_bf16_buf_.data(), embed_bf16_buf_.size() * 2u,
                       static_cast<size_t>(neuron_layout_.hidden));

    // 2. Fill dynamic RoPE cos/sin + decode mask (few hundred bytes!)
    auto rm_layout = plan_rope_mask_layout(1u, D, kv_bucket);
    fill_rope_and_mask_buffer(rope_host_buf_, rm_layout, cur_pos_, 1u, D, kv_bucket,
                              mc.rope_theta);
    rope_mask_ion_.upload(rope_host_buf_.data(), rope_host_buf_.size(), 0);

    // 3. Get cached 29-group plan (all 28 layers + output_norm + lm_head in 1 launch!)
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
        logits = forward_decode(next_tok, &hp, &npu, &d2s);
        auto ts0 = Clock::now();
        next_tok = sample_token(logits, sampling, rng);
        auto ts1 = Clock::now();

        res.decode_host_prep_ms += hp;
        res.decode_npu_ms += npu;
        res.decode_logits_sample_ms += d2s + ms_since(ts0, ts1);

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
