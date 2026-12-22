#include "whisper_state.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "half_pair.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend {

namespace {

void lookup_whisper_embedding_row_f32(const uint8_t* raw, ggml_type tp, uint32_t H, int32_t row_id,
                                      uint32_t max_rows, float* dst) {
    if (row_id < 0 || static_cast<uint32_t>(row_id) >= max_rows) {
        std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
        return;
    }
    const size_t row_bytes = ggml_row_size(tp, H);
    const uint8_t* src = raw + static_cast<size_t>(row_id) * row_bytes;
    if (tp == GGML_TYPE_F32) {
        std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(float));
    } else if (tp == GGML_TYPE_F16) {
        const auto* s16 = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < H; ++i) dst[i] = f16_to_f32(s16[i]);
    } else if (tp == GGML_TYPE_BF16) {
        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(src), dst, H);
    } else if (tp == GGML_TYPE_Q5_0) {
        auto v = dequantize_q5_0_to_f32(src, H);
        std::memcpy(dst, v.data(), static_cast<size_t>(H) * sizeof(float));
    } else {
        GgmlType gt{};
        if (map_ggml_quant_type(tp, gt)) {
            auto v = dequantize_raw_to_f32(src, H, gt);
            std::memcpy(dst, v.data(), static_cast<size_t>(H) * sizeof(float));
        } else {
            std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
        }
    }
}

} // namespace

namespace {

// These offsets are baked into the command stream. The launch path still
// binds the current slab, KV bases and aligned write address on every hit.
struct DecoderProgram {
    BackendContext& ctx;
    const MatchedEncDecDecoderGraph& g;
    WhisperBackendState& ws;
    BufferContext* wbuf;
    BareRuntime* rt;
    uint32_t M, vocab_pad, S_self_pad, S_cross_pad, B_kv_cross, self_stride, kv_write_rem;
    uint64_t self_layer_bytes, cross_layer_bytes;

    WhisperDecProgEntry build() const;
};

WhisperDecProgEntry DecoderProgram::build() const {
    WhisperDecProgEntry entry;
    entry.S_self_pad = S_self_pad;
    entry.B_kv_cross = B_kv_cross;
    entry.vocab_pad = vocab_pad;

    uint32_t max_ffn = 0;
    for (const auto& ly : g.layers) max_ffn = std::max(max_ffn, ly.ffn_size);

    uint64_t act_cur = 0;
    auto alloc_bf16 = [&](uint64_t elems) {
        uint64_t off = act_cur;
        act_cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
        return off;
    };
    const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
    const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
    const uint64_t off_q = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
    const uint64_t off_k = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
    const uint64_t off_v = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
    const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
    const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
    const uint64_t off_ffn_mid = alloc_bf16(static_cast<uint64_t>(M) * max_ffn);
    entry.off_hidden_in = off_hidden;
    entry.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

    uint64_t dyn_cur = 0;
    entry.off_self_mask = dyn_cur;
    dyn_cur += align_up_sz(static_cast<size_t>(M) * S_self_pad * sizeof(float), 4096u);
    entry.off_cross_tail_mask = dyn_cur;
    dyn_cur += align_up_sz(static_cast<size_t>(B_kv_cross) * sizeof(float), 4096u);
    entry.dyn_ion = rt->alloc_ion(static_cast<size_t>(dyn_cur));

    // Upload cross tail mask once into dyn_ion
    std::vector<float> cmask(B_kv_cross, 0.0f);
    if (S_cross_pad > g.n_audio_ctx) {
        const uint32_t valid_tail = g.n_audio_ctx - (S_cross_pad - B_kv_cross);
        for (uint32_t j = valid_tail; j < B_kv_cross; ++j) cmask[j] = -1e9f;
    }
    entry.dyn_ion.upload(cmask.data(), cmask.size() * sizeof(float), entry.off_cross_tail_mask);

    MultiCoreCmdBuffer cmd(rt->topology());
    cmd.emit_all_cores_barrier(0x18);

    for (size_t il = 0; il < g.layers.size(); ++il) {
        const auto& ly = g.layers[il];

        // 1. Pre-Self-Attention LayerNorm (fused with previous layer's FFN residual for il > 0)
        if (il == 0) {
            LayerNormConfig ln;
            ln.M = M;
            ln.hidden = g.hidden_size;
            ln.eps = ly.self_ln_eps;
            ln.has_bias = (ly.self_ln_b != nullptr);
            ln.tag_input = kTagActNeuron;
            ln.offset_input = off_hidden;
            ln.tag_weight = kTagLayerWeights;
            ln.offset_weight = wbuf->offset_of(ly.self_ln_w);
            ln.tag_bias = kTagLayerWeights;
            ln.offset_bias = ly.self_ln_b ? wbuf->offset_of(ly.self_ln_b) : 0ULL;
            ln.tag_output = kTagActNeuron;
            ln.offset_output = off_norm;
            ln.emit_end_barrier = true;
            ln.barrier_msg_id = 0x18;
            emit_layernorm_4core(cmd, ln);
        } else {
            ResidualLayerNormConfig rln;
            rln.M = M;
            rln.hidden = g.hidden_size;
            rln.eps = ly.self_ln_eps;
            rln.has_bias = (ly.self_ln_b != nullptr);
            rln.tag_a = kTagActNeuron;
            rln.offset_a = off_hidden;
            rln.tag_b = kTagActNeuron;
            rln.offset_b = off_proj_tmp;
            rln.tag_weight = kTagLayerWeights;
            rln.offset_weight = wbuf->offset_of(ly.self_ln_w);
            rln.tag_bias = kTagLayerWeights;
            rln.offset_bias = ly.self_ln_b ? wbuf->offset_of(ly.self_ln_b) : 0ULL;
            rln.tag_hidden_out = kTagActNeuron;
            rln.offset_hidden_out = off_hidden;
            rln.tag_norm_out = kTagActNeuron;
            rln.offset_norm_out = off_norm;
            rln.emit_end_barrier = true;
            rln.barrier_msg_id = 0x18;
            emit_residual_layernorm_4core(cmd, rln);
        }

        // 2. Self-Attention Q, K, V + Persistent Self-KV Write + Masked Attention
        emit_whisper_qkv(cmd, M, off_norm, off_q, off_k, off_v,
                         find_whisper_mat(ws.dec_wslab, wbuf, ly.self_q_w), ly.self_q_b,
                         find_whisper_mat(ws.dec_wslab, wbuf, ly.self_k_w), ly.self_k_b,
                         find_whisper_mat(ws.dec_wslab, wbuf, ly.self_v_w), ly.self_v_b, wbuf);

        {
            AudioAttentionConfig sac;
            sac.S_q = M;
            sac.S_kv = S_self_pad; // Full masked bucket [0..S_self_pad) with -1e9 mask on tail
            sac.kv_stride_seq = self_stride;
            sac.n_heads = g.n_heads;
            sac.head_dim = g.head_dim;
            sac.attn_scale = ly.self_attn_scale;
            sac.q_scale = ly.self_q_scale;
            sac.k_scale = ly.self_k_scale;
            sac.kv_already_head_major = true;
            sac.write_kv_to_cache = true;
            sac.has_attn_mask = true;
            sac.tag_act = kTagActNeuron;
            sac.offset_q = off_q;
            sac.offset_k_in = off_k;
            sac.offset_v_in = off_v;
            sac.offset_out = off_attn_out;
            sac.tag_kv_k = 5u;
            sac.tag_kv_v = 6u;
            sac.offset_kv_k = static_cast<uint64_t>(il) * self_layer_bytes;
            sac.offset_kv_v = static_cast<uint64_t>(il) * self_layer_bytes;
            sac.tag_kv_k_write = 7u;
            sac.tag_kv_v_write = 8u;
            sac.offset_kv_k_write = static_cast<uint64_t>(il) * self_layer_bytes;
            sac.offset_kv_v_write = static_cast<uint64_t>(il) * self_layer_bytes;
            sac.kv_write_rem_bytes = kv_write_rem;
            sac.tag_mask = 10u;
            sac.offset_mask = entry.off_self_mask;
            sac.emit_end_barrier = true;
            sac.barrier_msg_id = 0x18;
            emit_audio_attn_4core(cmd, sac);
        }

        emit_whisper_linear(cmd, M, off_attn_out, kTagActNeuron, off_proj_tmp,
                            find_whisper_mat(ws.dec_wslab, wbuf, ly.self_o_w), wbuf, ly.self_o_b);

        // 3. Fused Residual + Pre-Cross-Attention LayerNorm
        {
            ResidualLayerNormConfig rln_ca;
            rln_ca.M = M;
            rln_ca.hidden = g.hidden_size;
            rln_ca.eps = ly.cross_ln_eps;
            rln_ca.has_bias = (ly.cross_ln_b != nullptr);
            rln_ca.tag_a = kTagActNeuron;
            rln_ca.offset_a = off_hidden;
            rln_ca.tag_b = kTagActNeuron;
            rln_ca.offset_b = off_proj_tmp;
            rln_ca.tag_weight = kTagLayerWeights;
            rln_ca.offset_weight = wbuf->offset_of(ly.cross_ln_w);
            rln_ca.tag_bias = kTagLayerWeights;
            rln_ca.offset_bias = ly.cross_ln_b ? wbuf->offset_of(ly.cross_ln_b) : 0ULL;
            rln_ca.tag_hidden_out = kTagActNeuron;
            rln_ca.offset_hidden_out = off_hidden;
            rln_ca.tag_norm_out = kTagActNeuron;
            rln_ca.offset_norm_out = off_norm;
            rln_ca.emit_end_barrier = true;
            rln_ca.barrier_msg_id = 0x18;
            emit_residual_layernorm_4core(cmd, rln_ca);
        }

        // 4. Cross-Attention Q Projection + Persistent ION Cross-KV Attention (ZERO KV recompute!)
        emit_whisper_linear(cmd, M, off_norm, kTagActNeuron, off_q,
                            find_whisper_mat(ws.dec_wslab, wbuf, ly.cross_q_w), wbuf, ly.cross_q_b);

        {
            AudioAttentionConfig cac;
            cac.S_q = M;
            cac.S_kv = g.n_audio_ctx;
            cac.kv_stride_seq = S_cross_pad;
            cac.n_heads = g.n_heads;
            cac.head_dim = g.head_dim;
            cac.attn_scale = ly.cross_attn_scale;
            cac.q_scale = 1.0f;
            cac.k_scale = 1.0f;
            cac.kv_already_head_major = true;
            cac.write_kv_to_cache = false;
            cac.has_attn_mask = false;
            cac.tag_act = kTagActNeuron;
            cac.offset_q = off_q;
            cac.offset_out = off_attn_out;
            cac.tag_kv_k = kTagWhisperCrossK;
            cac.tag_kv_v = kTagWhisperCrossV;
            cac.offset_kv_k = static_cast<uint64_t>(il) * cross_layer_bytes;
            cac.offset_kv_v = static_cast<uint64_t>(il) * cross_layer_bytes;
            cac.tag_mask = 10u;
            cac.offset_mask = entry.off_cross_tail_mask;
            cac.emit_end_barrier = true;
            cac.barrier_msg_id = 0x18;
            emit_audio_attn_4core(cmd, cac);
        }

        emit_whisper_linear(cmd, M, off_attn_out, kTagActNeuron, off_proj_tmp,
                            find_whisper_mat(ws.dec_wslab, wbuf, ly.cross_o_w), wbuf, ly.cross_o_b);

        // 5. Fused Residual + Pre-FFN LayerNorm + GELU MLP
        {
            ResidualLayerNormConfig rln_ff;
            rln_ff.M = M;
            rln_ff.hidden = g.hidden_size;
            rln_ff.eps = ly.ffn_ln_eps;
            rln_ff.has_bias = (ly.ffn_ln_b != nullptr);
            rln_ff.tag_a = kTagActNeuron;
            rln_ff.offset_a = off_hidden;
            rln_ff.tag_b = kTagActNeuron;
            rln_ff.offset_b = off_proj_tmp;
            rln_ff.tag_weight = kTagLayerWeights;
            rln_ff.offset_weight = wbuf->offset_of(ly.ffn_ln_w);
            rln_ff.tag_bias = kTagLayerWeights;
            rln_ff.offset_bias = ly.ffn_ln_b ? wbuf->offset_of(ly.ffn_ln_b) : 0ULL;
            rln_ff.tag_hidden_out = kTagActNeuron;
            rln_ff.offset_hidden_out = off_hidden;
            rln_ff.tag_norm_out = kTagActNeuron;
            rln_ff.offset_norm_out = off_norm;
            rln_ff.emit_end_barrier = true;
            rln_ff.barrier_msg_id = 0x18;
            emit_residual_layernorm_4core(cmd, rln_ff);
        }

        emit_whisper_linear(cmd, M, off_norm, kTagActNeuron, off_ffn_mid,
                            find_whisper_mat(ws.dec_wslab, wbuf, ly.fc1_w), wbuf, ly.fc1_b,
                            ly.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh);
        emit_whisper_linear(cmd, M, off_ffn_mid, kTagActNeuron, off_proj_tmp,
                            find_whisper_mat(ws.dec_wslab, wbuf, ly.fc2_w), wbuf, ly.fc2_b);
    }

    // 6. Final Residual + Final LayerNorm + Vocabulary Projection (d_te padded to 64)
    {
        ResidualLayerNormConfig rln_f;
        rln_f.M = M;
        rln_f.hidden = g.hidden_size;
        rln_f.eps = g.final_ln_eps;
        rln_f.has_bias = (g.final_ln_b != nullptr);
        rln_f.tag_a = kTagActNeuron;
        rln_f.offset_a = off_hidden;
        rln_f.tag_b = kTagActNeuron;
        rln_f.offset_b = off_proj_tmp;
        rln_f.tag_weight = kTagLayerWeights;
        rln_f.offset_weight = wbuf->offset_of(g.final_ln_w);
        rln_f.tag_bias = kTagLayerWeights;
        rln_f.offset_bias = g.final_ln_b ? wbuf->offset_of(g.final_ln_b) : 0ULL;
        rln_f.tag_hidden_out = kTagActNeuron;
        rln_f.offset_hidden_out = off_hidden;
        rln_f.tag_norm_out = kTagActNeuron;
        rln_f.offset_norm_out = off_norm;
        rln_f.emit_end_barrier = true;
        rln_f.barrier_msg_id = 0x18;
        emit_residual_layernorm_4core(cmd, rln_f);
    }

    emit_whisper_linear(cmd, M, off_norm, kTagLogitsOut, 0ULL,
                        find_whisper_mat(ws.dec_wslab, wbuf, g.lm_head_w, vocab_pad),
                        wbuf, g.lm_head_b);

    cmd.finalize();
    entry.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
    return entry;
}

} // namespace

ggml_status execute_matched_encdec_decoder(BackendContext& ctx, const MatchedEncDecDecoderGraph& g) {
    if (g.layers.empty() || !g.logits_tensor || !g.tok_embd_w || !g.pos_embd_w ||
        !g.tok_ids || !g.pos_ids || !g.kq_mask) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = g.layers[0].self_ln_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& ly : g.layers) {
        if (ly.self_ln_w->buffer != w_ggml_buf || ly.self_q_w->buffer != w_ggml_buf ||
            ly.self_k_w->buffer != w_ggml_buf || ly.self_v_w->buffer != w_ggml_buf ||
            ly.self_o_w->buffer != w_ggml_buf || ly.cross_ln_w->buffer != w_ggml_buf ||
            ly.cross_q_w->buffer != w_ggml_buf || ly.cross_o_w->buffer != w_ggml_buf ||
            ly.ffn_ln_w->buffer != w_ggml_buf || ly.fc1_w->buffer != w_ggml_buf ||
            ly.fc2_w->buffer != w_ggml_buf) {
            return GGML_STATUS_FAILED;
        }
    }
    if (g.final_ln_w->buffer != w_ggml_buf || g.lm_head_w->buffer != w_ggml_buf) {
        return GGML_STATUS_FAILED;
    }

    auto& ws = get_whisper_state(ctx);

    // Ensure Cross-KV ION cache is populated & matches this decoder!
    uint32_t S_cross_pad = 0, B_kv_cross = 0;
    plan_audio_attn_scratch(g.n_audio_ctx, g.head_dim, S_cross_pad, B_kv_cross);
    const uint64_t cross_layer_bytes = align_up_sz(
        static_cast<size_t>(g.n_heads) * S_cross_pad * g.head_dim * sizeof(uint16_t), 4096u);
    if (!ws.cross_kv.valid ||
        ws.cross_kv.kv_k_tensor != g.kv_cross_k ||
        ws.cross_kv.kv_v_tensor != g.kv_cross_v ||
        ws.cross_kv.n_layers != g.layers.size() ||
        ws.cross_kv.S_enc != g.n_audio_ctx ||
        ws.cross_kv.n_heads != g.n_heads ||
        ws.cross_kv.head_dim != g.head_dim) {
        // Fallback: if decoder is invoked standalone without prior cross graph (e.g. bench),
        // allocate zeroed persistent Cross-KV ION of matching geometry.
        ws.cross_kv.k_ion.release();
        ws.cross_kv.v_ion.release();
        const size_t tot = static_cast<size_t>(cross_layer_bytes * g.layers.size());
        ws.cross_kv.k_ion = rt->alloc_ion(tot);
        ws.cross_kv.v_ion = rt->alloc_ion(tot);
        ws.cross_kv.k_ion.zero_range(0, tot);
        ws.cross_kv.v_ion.zero_range(0, tot);
        ws.cross_kv.kv_k_tensor = g.kv_cross_k;
        ws.cross_kv.kv_v_tensor = g.kv_cross_v;
        ws.cross_kv.n_layers = static_cast<uint32_t>(g.layers.size());
        ws.cross_kv.S_enc = g.n_audio_ctx;
        ws.cross_kv.S_pad = S_cross_pad;
        ws.cross_kv.n_heads = g.n_heads;
        ws.cross_kv.head_dim = g.head_dim;
        ws.cross_kv.layer_bytes = cross_layer_bytes;
        ws.cross_kv.valid = true;
    }

    // Ensure persistent Self-KV ION cache exists (zero-initialized to prevent NaN under poison!)
    const uint32_t self_stride = align_up(g.n_ctx, 256u);
    const uint64_t self_layer_bytes = align_up_sz(
        static_cast<size_t>(g.n_heads) * self_stride * g.head_dim * sizeof(uint16_t), 4096u);
    if (!ws.self_kv.valid ||
        ws.self_kv.kv_k_tensor != g.kv_self_k ||
        ws.self_kv.kv_v_tensor != g.kv_self_v ||
        ws.self_kv.n_layers != g.layers.size() ||
        ws.self_kv.n_ctx_stride != self_stride ||
        ws.self_kv.n_heads != g.n_heads ||
        ws.self_kv.head_dim != g.head_dim) {
        ws.self_kv.k_ion.release();
        ws.self_kv.v_ion.release();
        const size_t tot = static_cast<size_t>(self_layer_bytes * g.layers.size());
        ws.self_kv.k_ion = rt->alloc_ion(tot);
        ws.self_kv.v_ion = rt->alloc_ion(tot);
        ws.self_kv.k_ion.zero_range(0, tot);
        ws.self_kv.v_ion.zero_range(0, tot);
        ws.self_kv.kv_k_tensor = g.kv_self_k;
        ws.self_kv.kv_v_tensor = g.kv_self_v;
        ws.self_kv.n_layers = static_cast<uint32_t>(g.layers.size());
        ws.self_kv.n_ctx_stride = self_stride;
        ws.self_kv.n_heads = g.n_heads;
        ws.self_kv.head_dim = g.head_dim;
        ws.self_kv.layer_bytes = self_layer_bytes;
        ws.self_kv.valid = true;
    }

    // Pack all decoder weights + padded vocab LM head ONCE into dec_wslab.
    // Align vocab_pad to 1024 so 1/2/4-core per-core N divides cleanly by tn=256
    // (avoiding prime factors like 51904/4=12976=16*811 which force tn=16!).
    const uint32_t vocab_pad = align_up(g.vocab_size, 1024u);
    const uint64_t wslab_key = g.structural_hash ^ (static_cast<uint64_t>(vocab_pad) << 32);
    const auto t_dec_0 = std::chrono::steady_clock::now();
    bool dec_missed = false;
    if (!ws.dec_wslab.ion.valid() || ws.dec_wslab.key != wslab_key) {
        dec_missed = true;
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 8u + 1u);
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.self_q_w, 0});
            wreqs.push_back({ly.self_k_w, 0});
            wreqs.push_back({ly.self_v_w, 0});
            wreqs.push_back({ly.self_o_w, 0});
            wreqs.push_back({ly.cross_q_w, 0});
            wreqs.push_back({ly.cross_o_w, 0});
            wreqs.push_back({ly.fc1_w, 0});
            wreqs.push_back({ly.fc2_w, 0});
        }
        wreqs.push_back({g.lm_head_w, vocab_pad});
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, wslab_key, ws.dec_wslab)) {
            return GGML_STATUS_FAILED;
        }
    }

    // Cache host shadows of d_te and d_pe for <3 us GET_ROWS lookup!
    if (ws.host_d_te_tensor != g.tok_embd_w) {
        BufferContext* tbuf = find_buffer(g.tok_embd_w->buffer);
        const size_t nb = ggml_nbytes(g.tok_embd_w);
        ws.host_d_te_raw.resize(nb);
        if (tbuf) {
            tbuf->read_raw(tbuf->offset_of(g.tok_embd_w), ws.host_d_te_raw.data(), nb);
        } else if (g.tok_embd_w->data) {
            std::memcpy(ws.host_d_te_raw.data(), g.tok_embd_w->data, nb);
        } else {
            return GGML_STATUS_FAILED;
        }
        ws.host_d_te_type = g.tok_embd_w->type;
        ws.host_d_te_tensor = g.tok_embd_w;
    }
    if (ws.host_d_pe_tensor != g.pos_embd_w) {
        ws.host_d_pe_f32 = fetch_tensor_as_f32_flat(g.pos_embd_w);
        ws.host_d_pe_tensor = g.pos_embd_w;
    }

    // 256B-aligned Tag shift for kv_head write (only 2 parity variants for D=64!)
    const uint64_t kv_write_byte_off = static_cast<uint64_t>(g.kv_head) * g.head_dim * sizeof(uint16_t);
    const uint64_t kv_write_aligned_shift = kv_write_byte_off & ~255ULL;
    const uint32_t kv_write_rem = static_cast<uint32_t>(kv_write_byte_off & 255ULL);

    uint32_t S_self_pad = 0, B_kv_self = 0;
    plan_audio_attn_scratch(g.n_kv, g.head_dim, S_self_pad, B_kv_self);
    const uint32_t M = g.n_tokens;

    uint64_t dkey = g.structural_hash;
    dkey ^= (static_cast<uint64_t>(M) << 48) ^ (static_cast<uint64_t>(S_self_pad) << 32) ^
            (static_cast<uint64_t>(kv_write_rem) << 16) ^
            (static_cast<uint64_t>(rt->num_cores()) << 8) ^ rt->core_start();

    auto it = ws.dec_progs.find(dkey);
    if (it == ws.dec_progs.end()) {
        dec_missed = true;
        if (ws.dec_progs.size() >= WhisperBackendState::kMaxDecProgs && !ws.dec_prog_lru.empty()) {
            ws.dec_progs.erase(ws.dec_prog_lru.front());
            ws.dec_prog_lru.pop_front();
        }
        DecoderProgram program{ctx, g, ws, wbuf, rt, M, vocab_pad, S_self_pad, S_cross_pad, B_kv_cross,
                               self_stride, kv_write_rem, self_layer_bytes, cross_layer_bytes};
        it = ws.dec_progs.emplace(dkey, program.build()).first;
        ws.dec_prog_lru.push_back(dkey);
    }

    auto& entry = it->second;
    const auto t_dec_1 = std::chrono::steady_clock::now();

    // 1. Upload token + position embeddings [M, H] BF16
    std::vector<int32_t> tok_ids(M, 0), pos_ids(M, 0);
    read_tensor_to_host(g.tok_ids, tok_ids.data(), static_cast<size_t>(M) * sizeof(int32_t));
    read_tensor_to_host(g.pos_ids, pos_ids.data(), static_cast<size_t>(M) * sizeof(int32_t));

    const uint32_t H = g.hidden_size;
    const uint32_t te_rows = static_cast<uint32_t>(g.tok_embd_w->ne[1]);
    const uint32_t pe_rows = static_cast<uint32_t>(g.pos_embd_w->ne[1]);
    std::vector<float> te_row(H);
    std::vector<uint16_t> hidden_in_bf16(static_cast<size_t>(M) * H);
    for (uint32_t r = 0; r < M; ++r) {
        lookup_whisper_embedding_row_f32(ws.host_d_te_raw.data(), ws.host_d_te_type,
                                         H, tok_ids[r], te_rows, te_row.data());
        const int32_t pid = pos_ids[r];
        const float* pe = (pid >= 0 && static_cast<uint32_t>(pid) < pe_rows)
                              ? (ws.host_d_pe_f32.data() + static_cast<size_t>(pid) * H)
                              : nullptr;
        uint16_t* dst = hidden_in_bf16.data() + static_cast<size_t>(r) * H;
        for (uint32_t i = 0; i < H; ++i) {
            dst[i] = f32_to_bf16(te_row[i] + (pe ? pe[i] : 0.0f));
        }
    }
    entry.act_ion.upload(hidden_in_bf16.data(), hidden_in_bf16.size() * sizeof(uint16_t),
                         entry.off_hidden_in);

    // 2. Upload per-step padded F32 attention mask [M, S_self_pad] (clamp -inf to -1e9f!)
    std::vector<float> mask_raw = fetch_tensor_as_f32_flat(g.kq_mask);
    std::vector<float> mask_pad(static_cast<size_t>(M) * S_self_pad, -1e9f);
    for (uint32_t r = 0; r < M; ++r) {
        const float* src = mask_raw.data() + static_cast<size_t>(r) * g.n_kv;
        float* dst = mask_pad.data() + static_cast<size_t>(r) * S_self_pad;
        for (uint32_t c = 0; c < g.n_kv; ++c) {
            const float v = src[c];
            dst[c] = (std::isfinite(v) && v > -1e8f) ? v : -1e9f;
        }
    }
    entry.dyn_ion.upload(mask_pad.data(), mask_pad.size() * sizeof(float), entry.off_self_mask);

    // Ensure shared backend ctx.logits_ion has capacity for [M, vocab_pad] BF16
    const size_t logits_bytes = align_up_sz(
        static_cast<size_t>(M) * vocab_pad * sizeof(uint16_t), 4096u);
    if (!ctx.logits_ion.valid() || ctx.logits_ion.size() < logits_bytes) {
        ctx.logits_ion.release();
        ctx.logits_ion = rt->alloc_ion(logits_bytes);
    }

    // 3. Single 1/2/4-Core NPU Launch!
    const auto t_dec_2 = std::chrono::steady_clock::now();
    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({entry.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({ws.self_kv.k_ion.device_addr(), make_tagged_addr(5u, 0), 0});
    req.inputs.push_back({ws.self_kv.v_ion.device_addr(), make_tagged_addr(6u, 0), 0});
    req.inputs.push_back({ws.self_kv.k_ion.device_addr() + kv_write_aligned_shift, make_tagged_addr(7u, 0), 0});
    req.inputs.push_back({ws.self_kv.v_ion.device_addr() + kv_write_aligned_shift, make_tagged_addr(8u, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({entry.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
    req.inputs.push_back({ws.cross_kv.k_ion.device_addr(), make_tagged_addr(kTagWhisperCrossK, 0), 0});
    req.inputs.push_back({ws.cross_kv.v_ion.device_addr(), make_tagged_addr(kTagWhisperCrossV, 0), 0});
    req.inputs.push_back({ws.dec_wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    entry.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    const auto t_dec_3 = std::chrono::steady_clock::now();

    // 4. Zero-copy lazy PendingLogits registration: only rows actually read by ggml_backend_tensor_get
    //    are invalidated + NEON BF16->F32 converted directly into the caller's destination buffer!
    BufferContext* lbuf = g.logits_tensor->buffer ? find_buffer(g.logits_tensor->buffer) : nullptr;
    if (lbuf && ggml_is_contiguous(g.logits_tensor) && g.logits_tensor->type == GGML_TYPE_F32) {
        const uint64_t loff = lbuf->offset_of(g.logits_tensor);
        PendingLogitsEntry pe;
        pe.kind = PendingLogitsKind::ReadyIon;
        pe.backend_ctx = &ctx;
        pe.gen = ++ctx.pending_logits_gen;
        pe.n_outputs = M;
        pe.hidden_size = H;
        pe.vocab_size = g.vocab_size;
        pe.vocab_stride = vocab_pad;
        std::lock_guard<std::mutex> lk(lbuf->mu);
        lbuf->host_shadows.erase(loff);
        lbuf->pending_logits[loff] = pe;
    } else {
        std::vector<uint16_t> logits_bf16(static_cast<size_t>(M) * vocab_pad);
        ctx.logits_ion.download(logits_bf16.data(), logits_bf16.size() * sizeof(uint16_t), 0);
        std::vector<float> logits_f32(static_cast<size_t>(M) * g.vocab_size);
        for (uint32_t r = 0; r < M; ++r) {
            bf16_to_f32_vec(logits_bf16.data() + static_cast<size_t>(r) * vocab_pad,
                            logits_f32.data() + static_cast<size_t>(r) * g.vocab_size,
                            g.vocab_size);
        }
        store_f32_to_tensor(g.logits_tensor, logits_f32);
    }
    const auto t_dec_4 = std::chrono::steady_clock::now();
    if (ws.profile_enabled) {
        auto& pb = ws.prof_dec_by_m[M];
        pb.calls++;
        if (dec_missed) pb.misses++;
        pb.compile_ms += std::chrono::duration<double, std::milli>(t_dec_1 - t_dec_0).count();
        pb.host_in_ms += std::chrono::duration<double, std::milli>(t_dec_2 - t_dec_1).count();
        pb.npu_ms += std::chrono::duration<double, std::milli>(t_dec_3 - t_dec_2).count();
        pb.host_out_ms += std::chrono::duration<double, std::milli>(t_dec_4 - t_dec_3).count();
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
