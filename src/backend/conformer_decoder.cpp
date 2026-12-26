#include "conformer_state.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "cv84x6/jit_audio_encdec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <vector>

namespace cv84x6::backend {

namespace {

void hash_bytes_128(const void* data, size_t nbytes, uint64_t& out_lo, uint64_t& out_hi) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h1 = 0xcbf29ce484222325ULL ^ nbytes;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL ^ (nbytes << 13);
    size_t i = 0;
    for (; i + 8u <= nbytes; i += 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8u);
        h1 ^= v;
        h1 *= 0x100000001b3ULL;
        h2 ^= v + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
    }
    for (; i < nbytes; ++i) {
        h1 ^= p[i];
        h1 *= 0x100000001b3ULL;
        h2 = (h2 * 131ULL) ^ p[i];
    }
    out_lo = h1;
    out_hi = h2;
}

uint32_t choose_self_kv_bucket(uint32_t n_kv, uint32_t max_seq) {
    uint32_t b = 64u;
    while (b < n_kv && b < max_seq) {
        if (b < 256u) b += 64u;
        else if (b < 1024u) b += 256u;
        else b += 512u;
    }
    b = align_up(std::max<uint32_t>(n_kv, b), 64u);
    if (b > max_seq && (max_seq % 64u) == 0 && max_seq >= n_kv) b = max_seq;
    return b;
}

bool ensure_cross_kv_populated(BackendContext& ctx, BareRuntime* rt, BufferContext* wbuf,
                               const MatchedRopeEncDecDecoderGraph& g, ConformerBackendState& cs,
                               uint32_t S_cross_pad, uint64_t cross_layer_bytes) {
    std::vector<float> enc_f32 = fetch_tensor_as_f32_flat(g.embd_enc);
    uint64_t enc_lo = 0, enc_hi = 0;
    hash_bytes_128(enc_f32.data(), enc_f32.size() * sizeof(float), enc_lo, enc_hi);

    if (cs.cross_kv.valid &&
        cs.cross_kv.structural_hash == g.structural_hash &&
        cs.cross_kv.enc_hash_lo == enc_lo &&
        cs.cross_kv.enc_hash_hi == enc_hi &&
        cs.cross_kv.n_layers == g.layers.size() &&
        cs.cross_kv.n_enc == g.n_enc &&
        cs.cross_kv.S_pad == S_cross_pad &&
        cs.cross_kv.n_heads == g.n_cross_kv_heads &&
        cs.cross_kv.head_dim == g.head_dim &&
        cs.cross_kv.num_cores == rt->num_cores() &&
        cs.cross_kv.core_start == rt->core_start()) {
        return true;
    }

    const uint64_t total_kv_bytes = cross_layer_bytes * g.layers.size();
    if (!cs.cross_kv.k_ion.valid() || cs.cross_kv.k_ion.size() < total_kv_bytes) {
        cs.cross_kv.k_ion.release();
        cs.cross_kv.v_ion.release();
        cs.cross_kv.k_ion = rt->alloc_ion(static_cast<size_t>(total_kv_bytes));
        cs.cross_kv.v_ion = rt->alloc_ion(static_cast<size_t>(total_kv_bytes));
    }

    const uint64_t ckey = g.structural_hash ^
                          wbuf->base_addr ^
                          (static_cast<uint64_t>(g.n_enc) << 32) ^
                          (static_cast<uint64_t>(rt->num_cores()) << 16) ^
                          rt->core_start();
    auto it = cs.cross_kv_plans.find(ckey);
    if (it == cs.cross_kv_plans.end()) {
        ConformerCrossKvPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.n_enc = g.n_enc;
        plan.S_pad = S_cross_pad;
        plan.H = g.hidden_size;
        plan.n_heads = g.n_cross_kv_heads;
        plan.head_dim = g.head_dim;
        plan.layer_bytes = cross_layer_bytes;

        const uint32_t cross_kv_dim = g.n_cross_kv_heads * g.head_dim;
        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        const uint64_t off_enc_in = alloc_bf16(static_cast<uint64_t>(g.n_enc) * g.hidden_size);
        const uint64_t off_k_tmp = alloc_bf16(static_cast<uint64_t>(g.n_enc) * cross_kv_dim);
        const uint64_t off_v_tmp = alloc_bf16(static_cast<uint64_t>(g.n_enc) * cross_kv_dim);
        plan.off_enc_in = off_enc_in;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            emit_whisper_linear(cmd, g.n_enc, off_enc_in, kTagActNeuron, off_k_tmp,
                                find_whisper_mat(cs.dec_wslab, wbuf, ly.cross_k_w), wbuf, ly.cross_k_b);
            emit_whisper_linear(cmd, g.n_enc, off_enc_in, kTagActNeuron, off_v_tmp,
                                find_whisper_mat(cs.dec_wslab, wbuf, ly.cross_v_w), wbuf, ly.cross_v_b);

            if (ly.cross_k_norm_w) {
                RmsNormConfig rn;
                rn.M = g.n_enc * g.n_cross_kv_heads;
                rn.hidden = g.head_dim;
                rn.eps = ly.cross_qk_norm_eps;
                rn.has_weight = true;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_k_tmp;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = wbuf->offset_of(ly.cross_k_norm_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_k_tmp;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, rn);
            }

            CrossKvPackConfig pk;
            pk.S_kv = g.n_enc;
            pk.n_heads = g.n_cross_kv_heads;
            pk.head_dim = g.head_dim;
            pk.k_scale = 1.0f;
            pk.tag_in = kTagActNeuron;
            pk.offset_k_in = off_k_tmp;
            pk.offset_v_in = off_v_tmp;
            pk.tag_kv_k = kTagWhisperCrossK;
            pk.tag_kv_v = kTagWhisperCrossV;
            pk.offset_kv_k = static_cast<uint64_t>(il) * cross_layer_bytes;
            pk.offset_kv_v = static_cast<uint64_t>(il) * cross_layer_bytes;
            pk.emit_end_barrier = true;
            pk.barrier_msg_id = take_msg();
            emit_cross_kv_pack_4core(cmd, pk);
        }
        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = cs.cross_kv_plans.emplace(ckey, std::move(plan)).first;
    }

    auto& plan = it->second;
    std::vector<uint16_t> enc_bf16(enc_f32.size());
    f32_to_bf16_vec(enc_f32.data(), enc_bf16.data(), enc_f32.size());
    plan.act_ion.upload(enc_bf16.data(), enc_bf16.size() * sizeof(uint16_t), plan.off_enc_in);

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({cs.dec_wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    req.outputs.push_back({cs.cross_kv.k_ion.device_addr(), make_tagged_addr(kTagWhisperCrossK, 0), 0});
    req.outputs.push_back({cs.cross_kv.v_ion.device_addr(), make_tagged_addr(kTagWhisperCrossV, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    cs.cross_kv.structural_hash = g.structural_hash;
    cs.cross_kv.enc_hash_lo = enc_lo;
    cs.cross_kv.enc_hash_hi = enc_hi;
    cs.cross_kv.n_layers = static_cast<uint32_t>(g.layers.size());
    cs.cross_kv.n_enc = g.n_enc;
    cs.cross_kv.S_pad = S_cross_pad;
    cs.cross_kv.n_heads = g.n_cross_kv_heads;
    cs.cross_kv.head_dim = g.head_dim;
    cs.cross_kv.num_cores = rt->num_cores();
    cs.cross_kv.core_start = rt->core_start();
    cs.cross_kv.layer_bytes = cross_layer_bytes;
    cs.cross_kv.valid = true;
    return true;
}

} // namespace

ggml_status execute_matched_rope_encdec_decoder(BackendContext& ctx, const MatchedRopeEncDecDecoderGraph& g) {
    if (g.layers.empty() || !g.logits_tensor || !g.embd_enc || !g.output_norm_w || !g.lm_head_w) {
        return GGML_STATUS_FAILED;
    }
    if (g.n_cross_heads != g.n_cross_kv_heads) return GGML_STATUS_FAILED;
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    if (g.n_kv_heads < rt->num_cores() && (rt->num_cores() % g.n_kv_heads) != 0) {
        return GGML_STATUS_FAILED;
    }
    if (g.n_kv_heads >= rt->num_cores() && (g.n_kv_heads % rt->num_cores()) != 0) {
        return GGML_STATUS_FAILED;
    }

    ggml_backend_buffer_t w_ggml_buf = g.layers[0].self_norm_w->buffer;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;

    auto check_w = [&](const ggml_tensor* t) { return !t || t->buffer == w_ggml_buf; };
    if (!check_w(g.output_norm_w) || !check_w(g.lm_head_w) || !check_w(g.lm_head_b)) {
        return GGML_STATUS_FAILED;
    }
    for (const auto& ly : g.layers) {
        if (!check_w(ly.self_norm_w) || !check_w(ly.self_q_w) || !check_w(ly.self_q_b) ||
            !check_w(ly.self_k_w) || !check_w(ly.self_k_b) || !check_w(ly.self_v_w) || !check_w(ly.self_v_b) ||
            !check_w(ly.self_o_w) || !check_w(ly.self_o_b) ||
            !check_w(ly.self_q_norm_w) || !check_w(ly.self_k_norm_w) ||
            !check_w(ly.cross_norm_w) || !check_w(ly.cross_q_w) || !check_w(ly.cross_q_b) ||
            !check_w(ly.cross_k_w) || !check_w(ly.cross_k_b) || !check_w(ly.cross_v_w) || !check_w(ly.cross_v_b) ||
            !check_w(ly.cross_o_w) || !check_w(ly.cross_o_b) ||
            !check_w(ly.cross_q_norm_w) || !check_w(ly.cross_k_norm_w) ||
            !check_w(ly.ffn_norm_w) || !check_w(ly.ffn_gate_w) || !check_w(ly.ffn_gate_b) ||
            !check_w(ly.ffn_up_w) || !check_w(ly.ffn_up_b) || !check_w(ly.ffn_down_w) || !check_w(ly.ffn_down_b)) {
            return GGML_STATUS_FAILED;
        }
    }

    auto& cs = get_conformer_state(ctx);

    // 1. Pack/reuse all decoder linear weights in dec_wslab (zero-copy via wbuf->repacked_map!)
    const uint32_t vocab_pad = align_up(g.vocab_size, 1024u);
    const uint64_t wslab_key = g.structural_hash ^ wbuf->base_addr ^ (static_cast<uint64_t>(vocab_pad) << 32);
    if (!cs.dec_wslab.ion.valid() || cs.dec_wslab.key != wslab_key) {
        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 11u + 1u);
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.self_q_w, 0u});
            wreqs.push_back({ly.self_k_w, 0u});
            wreqs.push_back({ly.self_v_w, 0u});
            wreqs.push_back({ly.self_o_w, 0u});
            wreqs.push_back({ly.cross_q_w, 0u});
            wreqs.push_back({ly.cross_k_w, 0u});
            wreqs.push_back({ly.cross_v_w, 0u});
            wreqs.push_back({ly.cross_o_w, 0u});
            wreqs.push_back({ly.ffn_gate_w, 0u});
            wreqs.push_back({ly.ffn_up_w, 0u});
            wreqs.push_back({ly.ffn_down_w, 0u});
        }
        wreqs.push_back({g.lm_head_w, vocab_pad});
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, wslab_key, cs.dec_wslab)) {
            return GGML_STATUS_FAILED;
        }
    }

    // 2. Cache host token embedding table as BF16 via fetch_tensor_as_f32_flat
    //    (transparently handles in-place DQ2-repacked quantized tensors like tied Q8_0 token_embd!)
    if (g.tok_embd_w && cs.host_tok_embd_tensor != g.tok_embd_w) {
        auto embd_f32 = fetch_tensor_as_f32_flat(g.tok_embd_w);
        cs.host_tok_embd_bf16.resize(embd_f32.size());
        f32_to_bf16_vec(embd_f32.data(), cs.host_tok_embd_bf16.data(), embd_f32.size());
        cs.host_tok_embd_cols = static_cast<uint32_t>(g.tok_embd_w->ne[0]);
        cs.host_tok_embd_rows = static_cast<uint32_t>(g.tok_embd_w->ne[1]);
        cs.host_tok_embd_tensor = g.tok_embd_w;
    }

    // 3. Ensure persistent Self-KV ION cache (zero-initialized on allocation for poison safety)
    const uint32_t self_stride = align_up(g.max_seq, 256u);
    const uint64_t self_layer_bytes = align_up_sz(
        static_cast<size_t>(g.n_kv_heads) * self_stride * g.head_dim * sizeof(uint16_t), 4096u);
    if (!cs.self_kv.valid ||
        cs.self_kv.kv_k_tensor != g.layers[0].self_k_cache ||
        cs.self_kv.kv_v_tensor != g.layers[0].self_v_cache ||
        cs.self_kv.n_layers != g.layers.size() ||
        cs.self_kv.max_seq != self_stride ||
        cs.self_kv.n_kv_heads != g.n_kv_heads ||
        cs.self_kv.head_dim != g.head_dim) {
        cs.self_kv.k_ion.release();
        cs.self_kv.v_ion.release();
        const size_t tot = static_cast<size_t>(self_layer_bytes * g.layers.size());
        cs.self_kv.k_ion = rt->alloc_ion(tot);
        cs.self_kv.v_ion = rt->alloc_ion(tot);
        cs.self_kv.k_ion.zero_range(0, tot);
        cs.self_kv.v_ion.zero_range(0, tot);
        cs.self_kv.kv_k_tensor = g.layers[0].self_k_cache;
        cs.self_kv.kv_v_tensor = g.layers[0].self_v_cache;
        cs.self_kv.n_layers = static_cast<uint32_t>(g.layers.size());
        cs.self_kv.max_seq = self_stride;
        cs.self_kv.n_kv_heads = g.n_kv_heads;
        cs.self_kv.head_dim = g.head_dim;
        cs.self_kv.layer_bytes = self_layer_bytes;
        cs.self_kv.valid = true;
    }

    // 4. Populate/reuse persistent Cross-KV ION cache (keyed by full content hash of embd_enc)
    uint32_t S_cross_pad = 0, B_kv_cross = 0;
    plan_audio_attn_scratch(g.n_enc, g.head_dim, S_cross_pad, B_kv_cross);
    const uint64_t cross_layer_bytes = align_up_sz(
        static_cast<size_t>(g.n_cross_kv_heads) * S_cross_pad * g.head_dim * sizeof(uint16_t), 4096u);
    if (!ensure_cross_kv_populated(ctx, rt, wbuf, g, cs, S_cross_pad, cross_layer_bytes)) {
        return GGML_STATUS_FAILED;
    }

    // 5. Read per-step k_idxs, out_ids, and positions
    const uint32_t M = g.M;
    std::vector<int64_t> k_idxs = fetch_tensor_i64_flat(g.layers[0].self_k_idxs);
    if (k_idxs.size() < M) return GGML_STATUS_FAILED;
    for (uint32_t i = 0; i < M; ++i) {
        if (k_idxs[i] < 0 || static_cast<uint64_t>(k_idxs[i]) >= self_stride) return GGML_STATUS_FAILED;
    }

    std::vector<int32_t> out_ids;
    if (g.inp_out_ids && g.n_outputs > 0) {
        out_ids.resize(g.n_outputs, 0);
        if (!read_tensor_to_host(g.inp_out_ids, out_ids.data(), out_ids.size() * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        for (int32_t oid : out_ids) {
            if (oid < 0 || static_cast<uint32_t>(oid) >= M) return GGML_STATUS_FAILED;
        }
    }
    const bool tail_single_row = (!out_ids.empty() && out_ids.size() == 1u &&
                                  static_cast<uint32_t>(out_ids[0]) == M - 1u);
    const uint32_t M_head = tail_single_row ? 1u : M;

    // Group KV writes: M == 1 uses 256B-aligned runtime Tag shift; M > 1 uses explicit KvWriteRuns
    uint64_t kv_write_aligned_shift = 0;
    uint16_t kv_write_sub256 = 0;
    std::vector<KvWriteRun> kv_write_runs;
    uint64_t runs_hash = 0;
    if (M == 1u) {
        const uint64_t raw_off = static_cast<uint64_t>(k_idxs[0]) * g.head_dim * sizeof(uint16_t);
        kv_write_aligned_shift = raw_off & ~255ULL;
        kv_write_sub256 = static_cast<uint16_t>(raw_off & 255ULL);
    } else {
        uint32_t i = 0;
        while (i < M) {
            uint32_t j = i + 1u;
            while (j < M && k_idxs[j] == k_idxs[j - 1u] + 1) ++j;
            KvWriteRun run;
            run.tok_start = i;
            run.tok_len = j - i;
            run.cell_offset = static_cast<uint64_t>(k_idxs[i]);
            kv_write_runs.push_back(run);
            runs_hash ^= (static_cast<uint64_t>(run.tok_start) << 40) ^
                         (static_cast<uint64_t>(run.tok_len) << 20) ^ run.cell_offset;
            runs_hash *= 0x100000001b3ULL;
            i = j;
        }
    }

    const uint32_t kv_bucket = choose_self_kv_bucket(g.n_kv, self_stride);

    // 6. Build or fetch static decoder program
    uint64_t dkey = g.structural_hash ^ wbuf->base_addr;
    dkey ^= (static_cast<uint64_t>(M) << 48) ^ (static_cast<uint64_t>(kv_bucket) << 32) ^
            (static_cast<uint64_t>(S_cross_pad) << 16) ^
            (static_cast<uint64_t>(kv_write_sub256) << 8) ^
            (tail_single_row ? 0x80ULL : 0ULL) ^
            (static_cast<uint64_t>(rt->num_cores()) << 3) ^ rt->core_start();
    if (M > 1u) dkey ^= runs_hash;

    auto it = cs.dec_progs.find(dkey);
    if (it == cs.dec_progs.end()) {
        if (cs.dec_progs.size() >= ConformerBackendState::kMaxDecProgs && !cs.dec_prog_lru.empty()) {
            cs.dec_progs.erase(cs.dec_prog_lru.front());
            cs.dec_prog_lru.pop_front();
        }

        ConformerDecProgEntry entry;
        entry.M = M;
        entry.M_head = M_head;
        entry.kv_bucket = kv_bucket;
        entry.S_cross_pad = S_cross_pad;
        entry.vocab_pad = vocab_pad;
        entry.tail_single_row = tail_single_row;

        uint32_t max_ffn = 0;
        for (const auto& ly : g.layers) max_ffn = std::max(max_ffn, ly.ffn_size);
        const uint32_t kv_dim = g.n_kv_heads * g.head_dim;

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            const uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
        const uint64_t off_q = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
        const uint64_t off_k = alloc_bf16(static_cast<uint64_t>(M) * kv_dim);
        const uint64_t off_v = alloc_bf16(static_cast<uint64_t>(M) * kv_dim);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(M) * g.hidden_size);
        const uint64_t off_ffn_gate = alloc_bf16(static_cast<uint64_t>(M) * max_ffn);
        const uint64_t off_ffn_up = alloc_bf16(static_cast<uint64_t>(M) * max_ffn);
        entry.off_hidden_in = off_hidden;
        entry.off_result_norm = off_norm;
        entry.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        uint64_t dyn_cur = 0;
        const size_t cs_bytes = static_cast<size_t>(M) * (g.head_dim / 2u) * sizeof(float);
        entry.off_rope_cos = dyn_cur;
        dyn_cur += align_up_sz(std::max<size_t>(cs_bytes, 4096u), 4096u);
        entry.off_rope_sin = dyn_cur;
        dyn_cur += align_up_sz(std::max<size_t>(cs_bytes, 4096u), 4096u);
        entry.off_self_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(M) * kv_bucket * sizeof(float), 4096u);
        entry.off_cross_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(M) * S_cross_pad * sizeof(float), 4096u);
        entry.dyn_ion = rt->alloc_ion(static_cast<size_t>(dyn_cur));

        uint16_t next_msg = 0x18u;
        auto take_msg = [&]() -> uint16_t {
            const uint16_t m = next_msg;
            next_msg = (next_msg >= 0x26u) ? 0x18u : static_cast<uint16_t>(next_msg + 1u);
            return m;
        };

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(take_msg());

        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];

            // 1. Pre-Self-Attention RMSNorm (fused with previous FFN residual for il > 0)
            if (il == 0) {
                RmsNormConfig rn;
                rn.M = M;
                rn.hidden = g.hidden_size;
                rn.eps = ly.self_norm_eps;
                rn.has_weight = true;
                rn.tag_input = kTagActNeuron;
                rn.offset_input = off_hidden;
                rn.tag_weight = kTagLayerWeights;
                rn.offset_weight = wbuf->offset_of(ly.self_norm_w);
                rn.tag_output = kTagActNeuron;
                rn.offset_output = off_norm;
                rn.emit_end_barrier = true;
                rn.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, rn);
            } else {
                ResidualRmsNormConfig rrn;
                rrn.M = M;
                rrn.hidden = g.hidden_size;
                rrn.eps = ly.self_norm_eps;
                rrn.tag_a = kTagActNeuron;
                rrn.offset_a = off_hidden;
                rrn.tag_b = kTagActNeuron;
                rrn.offset_b = off_proj_tmp;
                rrn.tag_weight = kTagLayerWeights;
                rrn.offset_weight = wbuf->offset_of(ly.self_norm_w);
                rrn.tag_hidden_out = kTagActNeuron;
                rrn.offset_hidden_out = off_hidden;
                rrn.tag_norm_out = kTagActNeuron;
                rrn.offset_norm_out = off_norm;
                rrn.emit_end_barrier = true;
                rrn.barrier_msg_id = take_msg();
                emit_residual_rmsnorm_4core(cmd, rrn);
            }

            // 2. Self-Attention Q, K, V + QK-Norm + RoPE + KV Cache Write + GQA Online FA
            emit_whisper_qkv(cmd, M, off_norm, off_q, off_k, off_v,
                             find_whisper_mat(cs.dec_wslab, wbuf, ly.self_q_w), ly.self_q_b,
                             find_whisper_mat(cs.dec_wslab, wbuf, ly.self_k_w), ly.self_k_b,
                             find_whisper_mat(cs.dec_wslab, wbuf, ly.self_v_w), ly.self_v_b, wbuf);
            {
                GqaAttentionConfig gqa;
                gqa.M = M;
                gqa.kv_bucket = kv_bucket;
                gqa.max_seq = self_stride;
                gqa.n_heads = g.n_heads;
                gqa.n_kv_heads = g.n_kv_heads;
                gqa.head_dim = g.head_dim;
                gqa.rotary_dim = ly.self_has_rope ? static_cast<uint32_t>(ly.self_rope.n_dims) : 0u;
                gqa.has_rope = ly.self_has_rope;
                gqa.rope_interleaved = (ly.self_rope.mode == GGML_ROPE_TYPE_NORMAL);
                gqa.attn_scale = ly.self_attn_scale;
                gqa.has_qk_norm = (ly.self_q_norm_w != nullptr && ly.self_k_norm_w != nullptr);
                gqa.rms_eps = ly.self_qk_norm_eps;
                gqa.tag_q = kTagActNeuron;
                gqa.tag_k = kTagActNeuron;
                gqa.tag_v = kTagActNeuron;
                gqa.tag_out = kTagActNeuron;
                gqa.offset_q = off_q;
                gqa.offset_k = off_k;
                gqa.offset_v = off_v;
                gqa.offset_out = off_attn_out;
                gqa.tag_qk_norm_w = kTagLayerWeights;
                gqa.offset_q_norm_w = ly.self_q_norm_w ? wbuf->offset_of(ly.self_q_norm_w) : 0ULL;
                gqa.offset_k_norm_w = ly.self_k_norm_w ? wbuf->offset_of(ly.self_k_norm_w) : 0ULL;
                gqa.tag_kv_k_read = 5u;
                gqa.tag_kv_v_read = 6u;
                gqa.tag_kv_k_write = 7u;
                gqa.tag_kv_v_write = 8u;
                gqa.offset_kv_k_read = static_cast<uint64_t>(il) * self_layer_bytes;
                gqa.offset_kv_v_read = static_cast<uint64_t>(il) * self_layer_bytes;
                gqa.offset_kv_k_write = static_cast<uint64_t>(il) * self_layer_bytes;
                gqa.offset_kv_v_write = static_cast<uint64_t>(il) * self_layer_bytes;
                if (M == 1u) {
                    gqa.kv_write_sub256_offs[0] = kv_write_sub256;
                } else {
                    gqa.kv_write_runs = kv_write_runs;
                }
                gqa.tag_rope_mask = 10u;
                gqa.offset_rope_cos = entry.off_rope_cos;
                gqa.offset_rope_sin = entry.off_rope_sin;
                gqa.offset_attn_mask = entry.off_self_mask;
                gqa.emit_end_barrier = true;
                gqa.barrier_msg_id = take_msg();
                emit_gqa_attention_4core(cmd, gqa);
            }
            emit_whisper_linear(cmd, M, off_attn_out, kTagActNeuron, off_proj_tmp,
                                find_whisper_mat(cs.dec_wslab, wbuf, ly.self_o_w), wbuf, ly.self_o_b);

            // 3. Fused Residual + Pre-Cross-Attention RMSNorm
            {
                ResidualRmsNormConfig rrn_ca;
                rrn_ca.M = M;
                rrn_ca.hidden = g.hidden_size;
                rrn_ca.eps = ly.cross_norm_eps;
                rrn_ca.tag_a = kTagActNeuron;
                rrn_ca.offset_a = off_hidden;
                rrn_ca.tag_b = kTagActNeuron;
                rrn_ca.offset_b = off_proj_tmp;
                rrn_ca.tag_weight = kTagLayerWeights;
                rrn_ca.offset_weight = wbuf->offset_of(ly.cross_norm_w);
                rrn_ca.tag_hidden_out = kTagActNeuron;
                rrn_ca.offset_hidden_out = off_hidden;
                rrn_ca.tag_norm_out = kTagActNeuron;
                rrn_ca.offset_norm_out = off_norm;
                rrn_ca.emit_end_barrier = true;
                rrn_ca.barrier_msg_id = take_msg();
                emit_residual_rmsnorm_4core(cmd, rrn_ca);
            }

            // 4. Cross-Attention Q Projection + Per-Head Q-Norm + Cached Persistent Cross-KV Attention
            emit_whisper_linear(cmd, M, off_norm, kTagActNeuron, off_q,
                                find_whisper_mat(cs.dec_wslab, wbuf, ly.cross_q_w), wbuf, ly.cross_q_b);
            if (ly.cross_q_norm_w) {
                RmsNormConfig rn_q;
                rn_q.M = M * g.n_cross_heads;
                rn_q.hidden = g.head_dim;
                rn_q.eps = ly.cross_qk_norm_eps;
                rn_q.has_weight = true;
                rn_q.tag_input = kTagActNeuron;
                rn_q.offset_input = off_q;
                rn_q.tag_weight = kTagLayerWeights;
                rn_q.offset_weight = wbuf->offset_of(ly.cross_q_norm_w);
                rn_q.tag_output = kTagActNeuron;
                rn_q.offset_output = off_q;
                rn_q.emit_end_barrier = true;
                rn_q.barrier_msg_id = take_msg();
                emit_rmsnorm_4core(cmd, rn_q);
            }
            {
                AudioAttentionConfig cac;
                cac.S_q = M;
                cac.S_kv = S_cross_pad;
                cac.kv_stride_seq = S_cross_pad;
                cac.n_heads = g.n_cross_heads;
                cac.head_dim = g.head_dim;
                cac.attn_scale = ly.cross_attn_scale;
                cac.kv_already_head_major = true;
                cac.write_kv_to_cache = false;
                cac.has_attn_mask = true;
                cac.tag_act = kTagActNeuron;
                cac.offset_q = off_q;
                cac.offset_out = off_attn_out;
                cac.tag_kv_k = kTagWhisperCrossK;
                cac.tag_kv_v = kTagWhisperCrossV;
                cac.offset_kv_k = static_cast<uint64_t>(il) * cross_layer_bytes;
                cac.offset_kv_v = static_cast<uint64_t>(il) * cross_layer_bytes;
                cac.tag_mask = 10u;
                cac.offset_mask = entry.off_cross_mask;
                cac.emit_end_barrier = true;
                cac.barrier_msg_id = take_msg();
                emit_audio_attn_4core(cmd, cac);
            }
            emit_whisper_linear(cmd, M, off_attn_out, kTagActNeuron, off_proj_tmp,
                                find_whisper_mat(cs.dec_wslab, wbuf, ly.cross_o_w), wbuf, ly.cross_o_b);

            // 5. Fused Residual + Pre-FFN RMSNorm + SwiGLU FFN
            {
                ResidualRmsNormConfig rrn_ff;
                rrn_ff.M = M;
                rrn_ff.hidden = g.hidden_size;
                rrn_ff.eps = ly.ffn_norm_eps;
                rrn_ff.tag_a = kTagActNeuron;
                rrn_ff.offset_a = off_hidden;
                rrn_ff.tag_b = kTagActNeuron;
                rrn_ff.offset_b = off_proj_tmp;
                rrn_ff.tag_weight = kTagLayerWeights;
                rrn_ff.offset_weight = wbuf->offset_of(ly.ffn_norm_w);
                rrn_ff.tag_hidden_out = kTagActNeuron;
                rrn_ff.offset_hidden_out = off_hidden;
                rrn_ff.tag_norm_out = kTagActNeuron;
                rrn_ff.offset_norm_out = off_norm;
                rrn_ff.emit_end_barrier = true;
                rrn_ff.barrier_msg_id = take_msg();
                emit_residual_rmsnorm_4core(cmd, rrn_ff);
            }

            const auto& gm = find_whisper_mat(cs.dec_wslab, wbuf, ly.ffn_gate_w);
            const auto& um = find_whisper_mat(cs.dec_wslab, wbuf, ly.ffn_up_w);
            const auto& dm = find_whisper_mat(cs.dec_wslab, wbuf, ly.ffn_down_w);
            if (gm.is_dq2 && um.is_dq2 && !ly.ffn_gate_b && !ly.ffn_up_b &&
                (ly.ffn_size % 64u) == 0 && gm.group_size == um.group_size) {
                Dq2FusedSwiGluConfig fsg;
                fsg.M = M;
                fsg.K = g.hidden_size;
                fsg.N = ly.ffn_size;
                fsg.group_size = gm.group_size;
                fsg.gate_bits = gm.weight_bits;
                fsg.up_bits = um.weight_bits;
                fsg.act = GluAct::Silu;
                fsg.weight_signed = false;
                fsg.gate_sym_zp_bf16 = gm.sym_zp_bf16;
                fsg.up_sym_zp_bf16 = um.sym_zp_bf16;
                fsg.tag_input = kTagActNeuron;
                fsg.offset_input = off_norm;
                fsg.tag_output = kTagActNeuron;
                fsg.offset_output = off_ffn_gate;
                fsg.tag_weight = gm.weight_tag;
                fsg.tag_scale_zp = gm.weight_tag;
                fsg.tag_up_weight = um.weight_tag;
                fsg.tag_up_scale_zp = um.weight_tag;
                fsg.offset_gate_w = gm.w_offset;
                fsg.offset_gate_w_hi = gm.w_hi_offset;
                fsg.offset_gate_q = gm.q_offset;
                fsg.offset_up_w = um.w_offset;
                fsg.offset_up_w_hi = um.w_hi_offset;
                fsg.offset_up_q = um.q_offset;
                fsg.emit_barriers = false;
                emit_dq2_fused_swiglu_4core(cmd, fsg);
                cmd.emit_all_cores_barrier(take_msg());
            } else {
                emit_whisper_linear(cmd, M, off_norm, kTagActNeuron, off_ffn_gate, gm, wbuf, ly.ffn_gate_b);
                emit_whisper_linear(cmd, M, off_norm, kTagActNeuron, off_ffn_up, um, wbuf, ly.ffn_up_b);
                SwiGluConfig sg;
                sg.M = M;
                sg.ffn_size = ly.ffn_size;
                sg.act = GluAct::Silu;
                sg.tag_gate = kTagActNeuron;
                sg.offset_gate = off_ffn_gate;
                sg.tag_up = kTagActNeuron;
                sg.offset_up = off_ffn_up;
                sg.tag_output = kTagActNeuron;
                sg.offset_output = off_ffn_gate;
                sg.emit_end_barrier = true;
                sg.barrier_msg_id = take_msg();
                emit_swiglu_4core(cmd, sg);
            }
            emit_whisper_linear(cmd, M, off_ffn_gate, kTagActNeuron, off_proj_tmp, dm, wbuf, ly.ffn_down_b);
        }

        // 6. Final Residual + Output RMSNorm + LM Head
        {
            ResidualRmsNormConfig rrn_f;
            rrn_f.M = M;
            rrn_f.hidden = g.hidden_size;
            rrn_f.eps = g.output_norm_eps;
            rrn_f.tag_a = kTagActNeuron;
            rrn_f.offset_a = off_hidden;
            rrn_f.tag_b = kTagActNeuron;
            rrn_f.offset_b = off_proj_tmp;
            rrn_f.tag_weight = kTagLayerWeights;
            rrn_f.offset_weight = wbuf->offset_of(g.output_norm_w);
            rrn_f.tag_hidden_out = kTagActNeuron;
            rrn_f.offset_hidden_out = off_hidden;
            rrn_f.tag_norm_out = kTagActNeuron;
            rrn_f.offset_norm_out = off_norm;
            rrn_f.emit_end_barrier = true;
            rrn_f.barrier_msg_id = take_msg();
            emit_residual_rmsnorm_4core(cmd, rrn_f);
        }

        const uint64_t head_in_off = tail_single_row
                                         ? (off_norm + static_cast<uint64_t>(M - 1u) * g.hidden_size * 2ULL)
                                         : off_norm;
        emit_whisper_linear(cmd, M_head, head_in_off, kTagLogitsOut, 0ULL,
                            find_whisper_mat(cs.dec_wslab, wbuf, g.lm_head_w, vocab_pad),
                            wbuf, g.lm_head_b);

        cmd.finalize();
        entry.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = cs.dec_progs.emplace(dkey, std::move(entry)).first;
        cs.dec_prog_lru.push_back(dkey);
    }

    auto& entry = it->second;

    // 7. Upload input embeddings [M, H] BF16
    const uint32_t H = g.hidden_size;
    std::vector<uint16_t> hidden_in_bf16(static_cast<size_t>(M) * H);
    if (g.tok_embd_w && g.tok_ids) {
        std::vector<int32_t> tok_ids(M, 0);
        read_tensor_to_host(g.tok_ids, tok_ids.data(), static_cast<size_t>(M) * sizeof(int32_t));
        for (uint32_t r = 0; r < M; ++r) {
            uint16_t* dst = hidden_in_bf16.data() + static_cast<size_t>(r) * H;
            const int32_t tid = tok_ids[r];
            if (tid >= 0 && static_cast<uint32_t>(tid) < cs.host_tok_embd_rows && cs.host_tok_embd_cols == H) {
                std::memcpy(dst, cs.host_tok_embd_bf16.data() + static_cast<size_t>(tid) * H,
                            static_cast<size_t>(H) * sizeof(uint16_t));
            } else {
                std::memset(dst, 0, static_cast<size_t>(H) * sizeof(uint16_t));
            }
        }
    } else {
        auto in_f32 = fetch_tensor_as_f32_flat(g.input_embd);
        f32_to_bf16_vec(in_f32.data(), hidden_in_bf16.data(), hidden_in_bf16.size());
    }
    entry.act_ion.upload(hidden_in_bf16.data(), hidden_in_bf16.size() * sizeof(uint16_t), entry.off_hidden_in);

    // 8. Upload RoPE cos/sin
    if (g.layers[0].self_has_rope && g.inp_pos) {
        if (!cs.dec_rope_table.matches(g.layers[0].self_rope, g.head_dim, nullptr)) {
            build_rope_freq_table(g.layers[0].self_rope, nullptr, g.head_dim, cs.dec_rope_table);
        }
        std::vector<int32_t> pos(M, 0);
        read_tensor_to_host(g.inp_pos, pos.data(), static_cast<size_t>(M) * sizeof(int32_t));
        const size_t cs_elems = static_cast<size_t>(M) * (g.head_dim / 2u);
        std::vector<float> cos_buf(cs_elems), sin_buf(cs_elems);
        compute_ggml_rope_cos_sin_fast(cs.dec_rope_table, pos.data(), M, cos_buf.data(), sin_buf.data());
        entry.dyn_ion.upload(cos_buf.data(), cs_elems * sizeof(float), entry.off_rope_cos);
        entry.dyn_ion.upload(sin_buf.data(), cs_elems * sizeof(float), entry.off_rope_sin);
    }

    // 9. Upload Self-Attention mask [M, kv_bucket] F32 (clamping -inf to -1e9f)
    {
        auto raw_mask = fetch_tensor_as_f32_flat(g.layers[0].self_kq_mask);
        const uint32_t mask_cols = static_cast<uint32_t>(g.layers[0].self_kq_mask->ne[0]);
        std::vector<float> smask(static_cast<size_t>(M) * kv_bucket, -1e9f);
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t copy_c = std::min(g.n_kv, mask_cols);
            for (uint32_t c = 0; c < copy_c; ++c) {
                float v = raw_mask[static_cast<size_t>(r) * mask_cols + c];
                if (!std::isfinite(v) || v < -1e8f) v = -1e9f;
                smask[static_cast<size_t>(r) * kv_bucket + c] = v;
            }
        }
        entry.dyn_ion.upload(smask.data(), smask.size() * sizeof(float), entry.off_self_mask);
    }

    // 10. Upload Cross-Attention mask [M, S_cross_pad] F32 (valid [0..n_enc), padded tail = -1e9f)
    {
        std::vector<float> cmask(static_cast<size_t>(M) * S_cross_pad, -1e9f);
        if (g.layers[0].cross_kq_mask) {
            auto raw_cm = fetch_tensor_as_f32_flat(g.layers[0].cross_kq_mask);
            const uint32_t cm_cols = static_cast<uint32_t>(g.layers[0].cross_kq_mask->ne[0]);
            for (uint32_t r = 0; r < M; ++r) {
                const uint32_t copy_c = std::min(g.n_enc, cm_cols);
                for (uint32_t c = 0; c < copy_c; ++c) {
                    float v = raw_cm[static_cast<size_t>(r) * cm_cols + c];
                    if (!std::isfinite(v) || v < -1e8f) v = -1e9f;
                    cmask[static_cast<size_t>(r) * S_cross_pad + c] = v;
                }
            }
        } else {
            for (uint32_t r = 0; r < M; ++r) {
                std::fill_n(cmask.data() + static_cast<size_t>(r) * S_cross_pad, g.n_enc, 0.0f);
            }
        }
        entry.dyn_ion.upload(cmask.data(), cmask.size() * sizeof(float), entry.off_cross_mask);
    }

    // 11. Ensure logits output ION buffer
    const size_t logits_bytes = align_up_sz(
        static_cast<size_t>(entry.M_head) * entry.vocab_pad * sizeof(uint16_t), 4096u);
    if (!cs.logits_ion.valid() || cs.logits_ion.size() < logits_bytes) {
        cs.logits_ion.release();
        cs.logits_ion = rt->alloc_ion(logits_bytes);
    }

    // 12. Launch single-shot decoder step
    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({entry.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({cs.dec_wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    req.inputs.push_back({entry.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
    req.inputs.push_back({cs.self_kv.k_ion.device_addr(), make_tagged_addr(5u, 0), 0});
    req.inputs.push_back({cs.self_kv.v_ion.device_addr(), make_tagged_addr(6u, 0), 0});
    req.inputs.push_back({cs.cross_kv.k_ion.device_addr(), make_tagged_addr(kTagWhisperCrossK, 0), 0});
    req.inputs.push_back({cs.cross_kv.v_ion.device_addr(), make_tagged_addr(kTagWhisperCrossV, 0), 0});
    req.outputs.push_back({cs.self_kv.k_ion.device_addr() + kv_write_aligned_shift, make_tagged_addr(7u, 0), 0});
    req.outputs.push_back({cs.self_kv.v_ion.device_addr() + kv_write_aligned_shift, make_tagged_addr(8u, 0), 0});
    req.outputs.push_back({cs.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    entry.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    // 13. Read back logits [n_outputs, vocab_size] F32 into g.logits_tensor
    const uint32_t n_out = g.n_outputs;
    std::vector<uint16_t> logits_bf16(static_cast<size_t>(entry.M_head) * entry.vocab_pad);
    cs.logits_ion.download(logits_bf16.data(), logits_bf16.size() * sizeof(uint16_t), 0ULL);
    std::vector<float> logits_f32(static_cast<size_t>(n_out) * g.vocab_size);
    if (entry.tail_single_row) {
        bf16_to_f32_vec(logits_bf16.data(), logits_f32.data(), g.vocab_size);
    } else if (!out_ids.empty()) {
        for (uint32_t o = 0; o < n_out; ++o) {
            const uint32_t src_r = static_cast<uint32_t>(out_ids[o]);
            bf16_to_f32_vec(logits_bf16.data() + static_cast<size_t>(src_r) * entry.vocab_pad,
                            logits_f32.data() + static_cast<size_t>(o) * g.vocab_size,
                            g.vocab_size);
        }
    } else {
        for (uint32_t r = 0; r < n_out; ++r) {
            bf16_to_f32_vec(logits_bf16.data() + static_cast<size_t>(r) * entry.vocab_pad,
                            logits_f32.data() + static_cast<size_t>(r) * g.vocab_size,
                            g.vocab_size);
        }
    }
    store_f32_to_tensor(g.logits_tensor, logits_f32);

    // Optional: also populate result_norm_tensor when allocated (tiny [n_outputs, H] F32)
    if (g.result_norm_tensor && g.result_norm_tensor->data != nullptr &&
        static_cast<uint32_t>(g.result_norm_tensor->ne[1]) == n_out) {
        std::vector<uint16_t> rn_bf16(static_cast<size_t>(M) * H);
        entry.act_ion.download(rn_bf16.data(), rn_bf16.size() * sizeof(uint16_t), entry.off_result_norm);
        std::vector<float> rn_f32(static_cast<size_t>(n_out) * H);
        if (!out_ids.empty()) {
            for (uint32_t o = 0; o < n_out; ++o) {
                const uint32_t src_r = static_cast<uint32_t>(out_ids[o]);
                bf16_to_f32_vec(rn_bf16.data() + static_cast<size_t>(src_r) * H,
                                rn_f32.data() + static_cast<size_t>(o) * H, H);
            }
        } else {
            bf16_to_f32_vec(rn_bf16.data(), rn_f32.data(), rn_f32.size());
        }
        store_f32_to_tensor(g.result_norm_tensor, rn_f32);
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
