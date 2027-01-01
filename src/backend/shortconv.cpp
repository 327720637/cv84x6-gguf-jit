#include "bidir.hpp"
#include "multidomain.hpp"
#include "sampling.hpp"
#include "shortconv_request.hpp"
#include "bidir_linear.hpp"
#include "conversion.hpp"
#include "sequence.hpp"
#include "recurrent_move.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend {

bool is_shortconv_or_embdnorm_llm(const MatchedLlmGraph& g) {
    if (g.has_shortconv || g.has_value_residual || g.has_scaled_residual) return true;
    if (is_multidomain_llm(g)) return false;
    for (const auto& l : g.layers) {
        if (l.attn_output_gate || !l.has_rope) return false;
    }
    return g.has_embd_norm ||
           (g.has_lm_head && std::fabs(g.logit_scale - 1.0f) > 1e-6f);
}

ggml_status execute_matched_shortconv_llm_graph(BackendContext& ctx, const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BufferContext* wbuf0 = find_buffer(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;
    ShortConvRequest request{ctx, g, rt, wbuf0};
    if (!request.discover_domains() || !request.prepare_states() || !request.stage_inputs()) {
        return GGML_STATUS_FAILED;
    }
    return request.run();
}

bool ShortConvRequest::discover_domains() {
    layer_dom.assign(g.layers.size(), -1);
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.is_gdn || l.is_hc || l.is_moe || l.is_parallel_dense_moe) {
            return false;
        }
        if (l.attn_norm_w->buffer != wbuf0_hdl || l.w_down->buffer != wbuf0_hdl) {
            return false;
        }
        max_ffn = std::max(max_ffn, l.ffn_size);
        if (l.is_shortconv || l.has_parallel_shortconv) {
            if (!first_sc) first_sc = &l;
            if (l.shortconv_states_all && !rec_buf) {
                rec_buf = find_buffer(l.shortconv_states_all->buffer);
                if (!rec_buf) return false;
            }
            if (l.has_parallel_shortconv) {
                any_parallel_shortconv = true;
            }
            if (l.is_shortconv) continue;
        }
        if (l.is_value_residual_anchor) {
            v0_n_kv = l.n_kv_heads;
            v0_head_dim = l.head_dim;
        }
        if (l.has_value_residual) {
            if (!l.value_res_z_w || !l.value_res_lambda_w ||
                l.value_res_z_w->buffer != wbuf0_hdl || l.value_res_lambda_w->buffer != wbuf0_hdl ||
                l.value_res_z_w->type != GGML_TYPE_F32 || l.value_res_lambda_w->type != GGML_TYPE_F32) {
                return false;
            }
            any_value_res = true;
            const uint32_t z_dim = static_cast<uint32_t>(l.value_res_z_w->ne[1]);
            const uint32_t z_pad = static_cast<uint32_t>(align_up(z_dim, 64u));
            max_vres_z_padded = std::max(max_vres_z_padded, z_pad);
        }
        max_q_dim = std::max(max_q_dim, l.n_heads * l.head_dim);
        max_kv_dim = std::max(max_kv_dim, l.n_kv_heads * l.head_dim);
        if (l.attn_output_gate) {
            any_attn_gate = true;
            const uint32_t gdim = l.attn_output_gate_per_head ? l.n_heads : (l.n_heads * l.head_dim);
            max_gate_dim = std::max(max_gate_dim, gdim);
        }

        BufferContext* lkv = find_buffer(l.k_cache->buffer);
        if (!lkv) return false;
        const uint32_t l_max_seq = static_cast<uint32_t>(l.k_cache->ne[1]);
        const uint32_t l_n_streams = static_cast<uint32_t>(std::max<int64_t>(1, l.k_cache->ne[2]));
        if (l_n_streams > 1u) all_unified_kv = false;
        const uint32_t rdim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;

        int found = -1;
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dm = domains[d];
            if (dm.kv_buf == lkv && dm.max_seq == l_max_seq &&
                dm.n_kv_heads == l.n_kv_heads && dm.head_dim == l.head_dim &&
                dm.rotary_dim == rdim && dm.kq_mask == l.kq_mask &&
                dm.rope.mode == l.rope.mode && dm.rope.freq_base == l.rope.freq_base &&
                dm.rope.freq_scale == l.rope.freq_scale &&
                dm.rope.ext_factor == l.rope.ext_factor &&
                dm.rope.attn_factor == l.rope.attn_factor &&
                dm.rope.n_ctx_orig == l.rope.n_ctx_orig &&
                dm.rope.beta_fast == l.rope.beta_fast &&
                dm.rope.beta_slow == l.rope.beta_slow &&
                dm.rope.freq_factors == l.rope.freq_factors) {
                found = static_cast<int>(d);
                break;
            }
        }
        if (found < 0) {
            ScKvDomain dm;
            dm.kv_buf = lkv;
            dm.max_seq = l_max_seq;
            dm.n_kv_streams = l_n_streams;
            dm.n_kv_heads = l.n_kv_heads;
            dm.head_dim = l.head_dim;
            dm.rotary_dim = rdim;
            dm.kv_stream_bytes = static_cast<uint64_t>(l.n_kv_heads) * l_max_seq * l.head_dim * 2ULL;
            dm.rope = l.rope;
            dm.kq_mask = l.kq_mask;
            dm.first_layer = &l;
            found = static_cast<int>(domains.size());
            domains.push_back(std::move(dm));
        }
        layer_dom[i] = found;
    }
    if (domains.size() > 2u) return false;
    return true;
}

bool ShortConvRequest::prepare_states() {
    // 2. Pack transposed time-major shortconv conv_w [L_cache, H] F32 and BF16-converted
    //    value_res_z [z_padded, H] weights once into wbuf0->transposed_conv_w (Tag 16)
    sc_w_layer_offs.assign(g.layers.size(), UINT64_MAX);
    vres_z_layer_offs.assign(g.layers.size(), UINT64_MAX);
    vres_z_padded_dims.assign(g.layers.size(), 0u);
    if (first_sc || any_value_res) {
        uint64_t total_b = 0;
        for (size_t i = 0; i < g.layers.size(); ++i) {
            const auto& l = g.layers[i];
            if (l.is_shortconv || l.has_parallel_shortconv) {
                sc_w_layer_offs[i] = total_b;
                total_b = align_up(total_b + static_cast<uint64_t>(l.shortconv_kernel) * H * sizeof(float), 256ULL);
            }
            if (l.has_value_residual && l.value_res_z_w) {
                const uint32_t z_dim = static_cast<uint32_t>(l.value_res_z_w->ne[1]);
                const uint32_t z_pad = static_cast<uint32_t>(align_up(z_dim, 64u));
                vres_z_layer_offs[i] = total_b;
                vres_z_padded_dims[i] = z_pad;
                total_b = align_up(total_b + static_cast<uint64_t>(z_pad) * H * sizeof(uint16_t), 256ULL);
            }
        }
        const uint64_t pack_key = 0x5C00CAFE00000000ULL ^ g.structural_hash;
        std::lock_guard<std::mutex> lk(wbuf0->mu);
        auto it_w = wbuf0->transposed_conv_w.find(pack_key);
        if (it_w == wbuf0->transposed_conv_w.end()) {
            std::vector<uint8_t> host_buf(std::max<uint64_t>(4096ULL, total_b), 0);
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& l = g.layers[i];
                if (l.is_shortconv || l.has_parallel_shortconv) {
                    const auto* cw = l.shortconv_conv_w;
                    const uint32_t K = l.shortconv_kernel;
                    std::vector<float> raw(static_cast<size_t>(K) * H);
                    wbuf0->read_raw(wbuf0->offset_of(cw), raw.data(), raw.size() * sizeof(float));
                    float* dst = reinterpret_cast<float*>(host_buf.data() + sc_w_layer_offs[i]);
                    for (uint32_t ch = 0; ch < H; ++ch) {
                        for (uint32_t k = 0; k < K; ++k) {
                            dst[static_cast<size_t>(k) * H + ch] = raw[static_cast<size_t>(ch) * K + k];
                        }
                    }
                }
                if (l.has_value_residual && l.value_res_z_w) {
                    const uint32_t z_dim = static_cast<uint32_t>(l.value_res_z_w->ne[1]);
                    std::vector<float> raw_z(static_cast<size_t>(z_dim) * H);
                    wbuf0->read_raw(wbuf0->offset_of(l.value_res_z_w), raw_z.data(), raw_z.size() * sizeof(float));
                    uint16_t* dst = reinterpret_cast<uint16_t*>(host_buf.data() + vres_z_layer_offs[i]);
                    f32_to_bf16_vec(raw_z.data(), dst, raw_z.size());
                }
            }
            IonBuffer packed_ib = rt->alloc_ion(host_buf.size());
            packed_ib.upload(host_buf.data(), host_buf.size(), 0);
            sc_w_base = packed_ib.device_addr();
            wbuf0->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
        } else {
            sc_w_base = it_w->second.device_addr();
        }
    }

    // 3. Synchronize shortconv recurrent state slots (rs_zero / s_copy / rs_head) via RecurrentMove
    if (first_sc && first_sc->shortconv_states_all && rec_buf) {
        sc_n_seqs = first_sc->shortconv_n_seqs;
        sc_rs_head = first_sc->shortconv_rs_head;
        const uint32_t total_cells = static_cast<uint32_t>(first_sc->shortconv_states_all->ne[1]);
        uint32_t scopy_cnt = 0;
        if (!first_sc->shortconv_rs_in_place && first_sc->shortconv_s_copy) {
            if (first_sc->shortconv_s_copy->ne[0] < 0 ||
                first_sc->shortconv_s_copy->ne[0] > static_cast<int64_t>(total_cells)) {
                return false;
            }
            scopy_cnt = static_cast<uint32_t>(first_sc->shortconv_s_copy->ne[0]);
            ctx.host_scopy_buf.resize(scopy_cnt);
            if (scopy_cnt > 0 &&
                !read_tensor_to_host(first_sc->shortconv_s_copy, ctx.host_scopy_buf.data(),
                                     static_cast<size_t>(scopy_cnt) * sizeof(int32_t))) {
                return false;
            }
        }
        if (scopy_cnt > 0 || first_sc->shortconv_rs_zero >= 0) {
            const detail::RecurrentMove move(total_cells, first_sc->shortconv_rs_zero, sc_rs_head,
                                             ctx.host_scopy_buf.data(), scopy_cnt);
            if (!move.writes.empty()) {
                MultiCoreCmdBuffer mcmd(rt->topology());
                mcmd.emit_all_cores_barrier(0x18);
                for (const auto& l : g.layers) {
                    if ((!l.is_shortconv && !l.has_parallel_shortconv) || !l.shortconv_states_all) continue;
                    const uint64_t pitch = static_cast<uint64_t>(l.shortconv_states_all->nb[1]);
                    move.emit(mcmd, 4, rec_buf->offset_of(l.shortconv_states_all),
                              rec_buf->ion.size(), pitch, pitch);
                }
                mcmd.emit_all_cores_barrier(0x19);
                mcmd.finalize();
                UploadedCmdBuffer up = rt->upload_cmd_buffer(mcmd);
                MultiFullnetRequest mreq;
                mreq.inputs = {{rec_buf->base_addr, make_tagged_addr(4, 0), 0}};
                up.fill_request(mreq);
                rt->launch_sync(mreq);
                ctx.stats.multi_fullnet_launches++;
            }
        }
    }
    return true;
}

bool ShortConvRequest::stage_inputs() {
    // 4. Register KV cache layouts & read k_idxs / masks / positions for each FA domain
    for (auto& dm : domains) {
        std::lock_guard<std::mutex> lk(dm.kv_buf->mu);
        if (dm.kv_buf->kv_layouts.empty()) {
            const uint64_t tot = static_cast<uint64_t>(dm.n_kv_streams) * dm.kv_stream_bytes;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& l = g.layers[i];
                if (l.is_shortconv || layer_dom[i] < 0 || domains[static_cast<size_t>(layer_dom[i])].kv_buf != dm.kv_buf) {
                    continue;
                }
                for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                    if (!kt) continue;
                    const uint64_t boff = dm.kv_buf->offset_of(kt);
                    KvTensorLayout kvl;
                    kvl.base_off = boff;
                    kvl.end_off = boff + tot;
                    kvl.n_kv_heads = l.n_kv_heads;
                    kvl.max_seq = static_cast<uint32_t>(kt->ne[1]);
                    kvl.head_dim = l.head_dim;
                    kvl.n_streams = static_cast<uint32_t>(std::max<int64_t>(1, kt->ne[2]));
                    dm.kv_buf->kv_layouts[boff] = kvl;
                }
            }
        }
    }

    for (auto& dm : domains) {
        const auto& l0 = *dm.first_layer;
        if (!l0.k_idxs) return false;
        dm.k_idxs.resize(g.M);
        if (!read_tensor_to_host(l0.k_idxs, dm.k_idxs.data(), g.M * sizeof(int64_t))) return false;

        const float* ff_ptr = nullptr;
        if (dm.rope.freq_factors) {
            dm.freq_factors.resize(dm.rotary_dim / 2u);
            if (!read_tensor_to_host(dm.rope.freq_factors, dm.freq_factors.data(),
                                     dm.freq_factors.size() * sizeof(float))) {
                return false;
            }
            ff_ptr = dm.freq_factors.data();
        }
        build_rope_freq_table(dm.rope, ff_ptr, dm.head_dim, dm.rope_table);

        if (dm.kq_mask) {
            dm.mask_cols = static_cast<uint32_t>(dm.kq_mask->ne[0]);
            dm.mask_f16.resize(static_cast<size_t>(g.M) * dm.mask_cols);
            if (dm.kq_mask->type == GGML_TYPE_F16) {
                if (!read_tensor_to_host(dm.kq_mask, dm.mask_f16.data(), dm.mask_f16.size() * sizeof(uint16_t))) {
                    return false;
                }
            } else {
                std::vector<float> mf(dm.mask_f16.size());
                if (!read_tensor_to_host(dm.kq_mask, mf.data(), mf.size() * sizeof(float))) return false;
                for (size_t k = 0; k < mf.size(); ++k) dm.mask_f16[k] = f32_to_f16(mf[k]);
            }
        }
    }

    // Read positions [g.M]
    pos_host.resize(g.M);
    if (!domains.empty() && domains[0].rope.pos) {
        const bool is_mrope = (domains[0].rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
        pos_host.resize(is_mrope ? (4u * g.M) : g.M);
        if (!read_tensor_to_host(domains[0].rope.pos, pos_host.data(), pos_host.size() * sizeof(int32_t))) {
            return false;
        }
    }

    // Read optional inp_out_ids
    if (g.inp_out_ids && g.n_outputs > 0) {
        out_ids_host.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, out_ids_host.data(), g.n_outputs * sizeof(int32_t))) {
            return false;
        }
    }

    // 5. Prepare full input embeddings [g.M, H] BF16
    full_inp_bf16.resize(static_cast<size_t>(g.M) * H);
    apply_embd_norm_on_npu = false;
    if (ctx.opt_fused_get_rows && g.has_fused_get_rows && g.tok_embd_weight && g.tok_embd_ids &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer))) {
        std::vector<int32_t> tids(g.M);
        if (!read_tensor_to_host(g.tok_embd_ids, tids.data(), g.M * sizeof(int32_t))) return false;
        GgmlType gt{};
        if (!map_ggml_embd_type(g.tok_embd_weight->type, gt)) return false;
        dequant_embd_rows_to_bf16(g.tok_embd_weight, gt, tids.data(), g.M, H, g.tok_embd_scale, full_inp_bf16.data());
        apply_embd_norm_on_npu = g.has_embd_norm;
    } else {
        std::vector<float> emb_f32(static_cast<size_t>(g.M) * H);
        if (!read_tensor_to_host(g.input_embd, emb_f32.data(), emb_f32.size() * sizeof(float))) {
            return false;
        }
        f32_to_bf16_vec(emb_f32.data(), full_inp_bf16.data(), emb_f32.size());
    }

    // Resolve output head buffer (may differ from wbuf0 for tied output.weight)
    if (g.has_lm_head) {
        if (g.lm_head_w->type == GGML_TYPE_BF16) {
            head_buf = find_buffer(g.lm_head_w->buffer);
            if (!head_buf) return false;
            lm_head_bf16 = true;
            lm_meta = {};
            lm_meta.w_offset = head_buf->offset_of(g.lm_head_w);
            lm_meta.weight_bits = 16u;
            lm_meta.group_size = 32u;
        } else if (g.lm_head_w->type == GGML_TYPE_F32) {
            head_buf = find_buffer(g.lm_head_w->buffer);
            if (!head_buf || (g.has_output_norm && g.output_norm_w->buffer != wbuf0_hdl)) return false;
            const uint64_t f32_off = head_buf->offset_of(g.lm_head_w);
            const uint64_t pack_key = 0xF32EAD0000000000ULL ^ f32_off;
            std::lock_guard<std::mutex> lk(head_buf->mu);
            auto it_h = head_buf->transposed_conv_w.find(pack_key);
            if (it_h == head_buf->transposed_conv_w.end()) {
                const size_t n_elems = static_cast<size_t>(g.vocab_size) * H;
                std::vector<float> raw_f32(n_elems);
                head_buf->read_raw(f32_off, raw_f32.data(), n_elems * sizeof(float));
                std::vector<uint16_t> bf16_w(n_elems);
                f32_to_bf16_vec(raw_f32.data(), bf16_w.data(), n_elems);
                IonBuffer packed_ib = rt->alloc_ion(align_up(n_elems * sizeof(uint16_t), 4096ULL));
                packed_ib.upload(bf16_w.data(), n_elems * sizeof(uint16_t), 0);
                lm_head_f32_base = packed_ib.device_addr();
                head_buf->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
            } else {
                lm_head_f32_base = it_h->second.device_addr();
            }
            lm_head_bf16 = true;
            lm_meta = {};
            lm_meta.w_offset = 0ULL;
            lm_meta.weight_bits = 16u;
            lm_meta.group_size = 32u;
        } else if (!resolve_weight_meta(g.lm_head_w, head_buf, lm_meta)) {
            return false;
        }
    }
    return true;
}

ggml_status ShortConvRequest::run() {
    // Process per-sequence in 256-token chunks for prefill, or 1-launch batched decode for B=1..8 unified KV!
    const uint32_t n_seqs = std::max<uint32_t>(1u, sc_n_seqs);
    const uint32_t seq_tokens = g.M / n_seqs;
    if (seq_tokens * n_seqs != g.M) return GGML_STATUS_FAILED;
    uint32_t chunk_cap = std::min<uint32_t>(seq_tokens, 256u);
    if (num_cores == 1u && any_value_res) {
        chunk_cap = std::min<uint32_t>(chunk_cap, 128u);
    }
    bool can_batched_decode =
        (n_seqs >= 2u && n_seqs <= GqaAttentionConfig::kMaxTagStreams &&
         seq_tokens == 1u && domains.size() <= 2u &&
         (!rec_buf || !first_sc || !first_sc->shortconv_states_all ||
          ((static_cast<uint64_t>(sc_rs_head) *
            static_cast<uint64_t>(first_sc->shortconv_states_all->nb[1])) & 255ULL) == 0ULL));
    if (can_batched_decode && !all_unified_kv) {
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dm = domains[d];
            if (dm.n_kv_streams <= 1u) continue;
            if (dm.k_idxs[0] < 0) { can_batched_decode = false; break; }
            const uint64_t base_strm = static_cast<uint64_t>(dm.k_idxs[0]) / dm.max_seq;
            if (((base_strm * dm.kv_stream_bytes) & 255ULL) != 0ULL) {
                can_batched_decode = false;
                break;
            }
            for (uint32_t s = 0; s < n_seqs; ++s) {
                if (dm.k_idxs[s] < 0 ||
                    static_cast<uint64_t>(dm.k_idxs[s]) / dm.max_seq != base_strm + s) {
                    can_batched_decode = false;
                    break;
                }
            }
            if (!can_batched_decode) break;
        }
    }
    const bool single_chunk = (n_seqs == 1u && seq_tokens <= chunk_cap);

    auto check_contig_head_in_range = [&](uint32_t range_start, uint32_t range_len, uint32_t& out_rel_row0) -> bool {
        if (!g.has_lm_head || g.n_outputs == 0) return false;
        if (!g.inp_out_ids) {
            if (range_start == 0u && g.n_outputs <= range_len) {
                out_rel_row0 = 0u;
                return true;
            }
            return false;
        }
        if (out_ids_host.empty() || out_ids_host[0] < 0) return false;
        const uint32_t r0 = static_cast<uint32_t>(out_ids_host[0]);
        if (r0 < range_start || r0 + g.n_outputs > range_start + range_len) return false;
        for (uint32_t i = 1u; i < g.n_outputs; ++i) {
            if (out_ids_host[i] != out_ids_host[0] + static_cast<int32_t>(i)) return false;
        }
        out_rel_row0 = r0 - range_start;
        return true;
    };

    const bool want_norm_out =
        g.has_output_norm &&
        ((g.output_norm_tensor != nullptr &&
          (!g.has_lm_head || (g.output_norm_tensor->flags & GGML_TENSOR_FLAG_OUTPUT) != 0)) ||
         (g.h_nextn_tensor != nullptr &&
          (!g.has_lm_head || (g.h_nextn_tensor->flags & GGML_TENSOR_FLAG_OUTPUT) != 0)));
    const bool need_all_hidden_for_norm =
        want_norm_out &&
        (!g.has_lm_head ||
         (g.output_norm_tensor != nullptr && static_cast<uint32_t>(g.output_norm_tensor->ne[1]) == g.M &&
          g.n_outputs != g.M) ||
         (g.h_nextn_tensor != nullptr && static_cast<uint32_t>(g.h_nextn_tensor->ne[1]) == g.M &&
          g.n_outputs != g.M));

    if (can_batched_decode) {
        uint32_t rel_row0 = 0;
        head_fused_directly = check_contig_head_in_range(0u, g.M, rel_row0);
        if ((!head_fused_directly && g.has_lm_head && g.n_outputs > 0) || need_all_hidden_for_norm) {
            all_hidden_bf16.resize(static_cast<size_t>(g.M) * H);
        }
        auto st = run_batched_decode(head_fused_directly, head_fused_directly ? g.n_outputs : 0u, rel_row0);
        if (st != GGML_STATUS_SUCCESS) return st;
        return output();
    }

    if (single_chunk) {
        uint32_t rel_row0 = 0;
        head_fused_directly = check_contig_head_in_range(0u, g.M, rel_row0);
        if (need_all_hidden_for_norm) {
            all_hidden_bf16.resize(static_cast<size_t>(g.M) * H);
        }
        auto st = run_chunk(0, g.M, sc_rs_head, head_fused_directly,
                            head_fused_directly ? g.n_outputs : 0u, rel_row0);
        if (st != GGML_STATUS_SUCCESS) return st;
        return output();
    }

    // Multi-chunk single-stream prefill: fuse lm_head directly into the final chunk if all out_ids lie there!
    uint32_t last_t0 = ((seq_tokens - 1u) / chunk_cap) * chunk_cap;
    uint32_t last_cm = seq_tokens - last_t0;
    uint32_t tail_head_row0 = 0;
    if (n_seqs == 1u && check_contig_head_in_range(last_t0, last_cm, tail_head_row0)) {
        head_fused_directly = true;
    } else if (g.has_lm_head && g.n_outputs > 0) {
        all_hidden_bf16.resize(static_cast<size_t>(g.M) * H);
    }
    if (need_all_hidden_for_norm && all_hidden_bf16.empty()) {
        all_hidden_bf16.resize(static_cast<size_t>(g.M) * H);
    }

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t seq_base = s * seq_tokens;
        for (uint32_t t0 = 0; t0 < seq_tokens; t0 += chunk_cap) {
            const uint32_t cm = std::min(chunk_cap, seq_tokens - t0);
            const bool fuse_tail = head_fused_directly && (n_seqs == 1u) && (t0 == last_t0);
            auto st = run_chunk(seq_base + t0, cm, sc_rs_head + s, fuse_tail,
                                fuse_tail ? g.n_outputs : 0u, fuse_tail ? tail_head_row0 : 0u);
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }

    return output();
}

ggml_status ShortConvRequest::output() {
    // If head was not fused into the single launch, gather requested output rows and run standalone NPU head
    if (g.has_lm_head && g.n_outputs > 0 && !head_fused_directly) {
        if (all_hidden_bf16.empty()) {
            all_hidden_bf16.resize(static_cast<size_t>(g.M) * H);
            ctx.neuron_ion.download(all_hidden_bf16.data(), all_hidden_bf16.size() * sizeof(uint16_t), 0);
        }
        std::vector<uint16_t> sel_bf16(static_cast<size_t>(g.n_outputs) * H);
        for (uint32_t i = 0; i < g.n_outputs; ++i) {
            const uint32_t src_r = g.inp_out_ids ? static_cast<uint32_t>(out_ids_host[i]) : i;
            std::memcpy(sel_bf16.data() + static_cast<size_t>(i) * H,
                        all_hidden_bf16.data() + static_cast<size_t>(src_r) * H,
                        H * sizeof(uint16_t));
        }
        const uint64_t need_act = align_up(static_cast<uint64_t>(g.n_outputs) * H * 2ULL, 4096ULL) * 2ULL;
        const uint64_t need_log = align_up(static_cast<uint64_t>(g.n_outputs) * g.vocab_size * 2ULL, 4096ULL);
        if (!ctx.neuron_ion.valid() || ctx.neuron_ion.size() < need_act) ctx.neuron_ion = rt->alloc_ion(need_act);
        if (!ctx.logits_ion.valid() || ctx.logits_ion.size() < need_log) ctx.logits_ion = rt->alloc_ion(need_log);
        const uint64_t h_off = 0ULL;
        const uint64_t n_off = align_up(static_cast<uint64_t>(g.n_outputs) * H * 2ULL, 4096ULL);
        ctx.neuron_ion.upload(sel_bf16.data(), sel_bf16.size() * sizeof(uint16_t), h_off);

        MultiCoreCmdBuffer hcmd(rt->topology());
        uint16_t msg = 0x18;
        hcmd.emit_all_cores_barrier(msg++);
        RmsNormConfig on;
        on.M = g.n_outputs; on.hidden = H; on.eps = g.output_norm_eps;
        on.has_weight = true; on.weight_scale = g.logit_scale;
        on.tag_input = kTagActNeuron;
        on.tag_weight = (g.output_norm_w->buffer == wbuf0_hdl) ? kTagLayerWeights : kTagHeadWeights;
        on.tag_output = kTagActNeuron;
        on.offset_input = h_off;
        on.offset_weight = (g.output_norm_w->buffer == wbuf0_hdl)
                               ? wbuf0->offset_of(g.output_norm_w)
                               : head_buf->offset_of(g.output_norm_w);
        on.offset_output = n_off;
        on.emit_end_barrier = true;
        on.barrier_msg_id = msg++;
        emit_rmsnorm_4core(hcmd, on);

        if (lm_head_bf16) {
            Bf16MatMulConfig lm;
            lm.M = g.n_outputs; lm.K = H; lm.N = g.vocab_size;
            lm.tag_input = kTagActNeuron; lm.tag_output = kTagLogitsOut;
            lm.tag_weight = kTagHeadWeights;
            lm.offset_input = n_off; lm.offset_output = 0ULL;
            lm.offset_weight = lm_meta.w_offset;
            lm.emit_barriers = false;
            emit_bf16_matmul_4core(hcmd, lm);
        } else {
            Dq2MatMulConfig lm;
            lm.M = g.n_outputs; lm.K = H; lm.N = g.vocab_size;
            lm.group_size = lm_meta.group_size; lm.weight_bits = lm_meta.weight_bits;
            lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
            lm.tag_input = kTagActNeuron; lm.tag_output = kTagLogitsOut;
            lm.tag_weight = kTagHeadWeights; lm.tag_scale_zp = kTagHeadWeights;
            lm.offset_input = n_off; lm.offset_output = 0ULL;
            lm.offset_weight = lm_meta.w_offset; lm.offset_scale_zp = lm_meta.q_offset;
            lm.emit_barriers = false;
            emit_dq2_matmul_4core(hcmd, lm);
        }
        if (g.logit_softcap > 0.0f) {
            hcmd.emit_all_cores_barrier(msg++);
            LogitSoftcapConfig sc;
            sc.M = g.n_outputs; sc.N = g.vocab_size; sc.cap = g.logit_softcap;
            sc.tag_input = kTagLogitsOut; sc.tag_output = kTagLogitsOut;
            sc.emit_end_barrier = true; sc.barrier_msg_id = msg++;
            emit_logit_softcap_4core(hcmd, sc);
        } else {
            hcmd.emit_all_cores_barrier(msg++);
        }
        hcmd.finalize();
        UploadedCmdBuffer hup = rt->upload_cmd_buffer(hcmd);
        MultiFullnetRequest hreq;
        hreq.inputs = {
            {ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
            {wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
            {(lm_head_f32_base != 0) ? lm_head_f32_base : head_buf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0},
        };
        hreq.outputs = {
            {ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0},
        };
        hup.fill_request(hreq);
        rt->launch_sync(hreq);
        ctx.stats.multi_fullnet_launches++;
        last_norm_ion_off = n_off;
    }

    // 5b. Deliver result_norm / t_embd when marked OUTPUT (e.g. embedding mode or audio/speech hidden state)
    if (g.has_output_norm && g.output_norm_w) {
        auto write_norm_target = [&](const ggml_tensor* dst) {
            if (!dst) return;
            const bool is_out = !g.has_lm_head || ((dst->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
            if (!is_out) return;
            const uint32_t dst_rows = static_cast<uint32_t>(dst->ne[1]);
            if (dst_rows == 0 || static_cast<uint32_t>(dst->ne[0]) != H) return;
            const size_t n_elems = static_cast<size_t>(dst_rows) * H;
            ctx.host_f32_hnextn.resize(n_elems);
            if (g.has_lm_head && g.n_outputs == dst_rows) {
                const uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<const uint8_t*>(ctx.neuron_ion.map()) : nullptr;
                if (m_neu) {
                    ctx.neuron_ion.invalidate(last_norm_ion_off, n_elems * sizeof(uint16_t));
                    bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(m_neu + last_norm_ion_off),
                                    ctx.host_f32_hnextn.data(), n_elems);
                } else {
                    ctx.host_bf16_out.resize(n_elems);
                    ctx.neuron_ion.download(ctx.host_bf16_out.data(), n_elems * sizeof(uint16_t), last_norm_ion_off);
                    bf16_to_f32_vec(ctx.host_bf16_out.data(), ctx.host_f32_hnextn.data(), n_elems);
                }
                if (std::fabs(g.logit_scale - 1.0f) > 1e-6f && std::fabs(g.logit_scale) > 1e-12f) {
                    const float inv_s = 1.0f / g.logit_scale;
                    for (size_t k = 0; k < n_elems; ++k) ctx.host_f32_hnextn[k] *= inv_s;
                }
            } else if (!all_hidden_bf16.empty() && all_hidden_bf16.size() >= static_cast<size_t>(g.M) * H) {
                std::vector<float> gamma(H);
                BufferContext* nbuf = (g.output_norm_w->buffer == wbuf0_hdl) ? wbuf0 : head_buf;
                if (!nbuf) return;
                nbuf->read_raw(nbuf->offset_of(g.output_norm_w), gamma.data(), H * sizeof(float));
                for (uint32_t r = 0; r < dst_rows; ++r) {
                    const uint32_t src_r = (dst_rows == g.M || !g.inp_out_ids)
                                               ? r
                                               : static_cast<uint32_t>(out_ids_host[r]);
                    if (src_r >= g.M) continue;
                    const uint16_t* src_p = all_hidden_bf16.data() + static_cast<size_t>(src_r) * H;
                    float* dst_p = ctx.host_f32_hnextn.data() + static_cast<size_t>(r) * H;
                    bf16_to_f32_vec(src_p, dst_p, H);
                    double sum2 = 0.0;
                    for (uint32_t k = 0; k < H; ++k) {
                        const double v = static_cast<double>(dst_p[k]);
                        sum2 += v * v;
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(sum2 / H) + g.output_norm_eps);
                    for (uint32_t k = 0; k < H; ++k) {
                        dst_p[k] = bf16_to_f32(f32_to_bf16(dst_p[k] * inv * gamma[k]));
                    }
                }
            } else {
                return;
            }
            write_tensor_from_host(dst, ctx.host_f32_hnextn.data(), n_elems * sizeof(float), /*keep_shadow=*/true);
        };
        write_norm_target(g.output_norm_tensor);
        if (g.h_nextn_tensor != nullptr && g.h_nextn_tensor != g.output_norm_tensor) {
            write_norm_target(g.h_nextn_tensor);
        }
    }

    // 6. Deliver logits / backend sampling
    if (g.has_lm_head && g.n_outputs > 0 && g.logits_tensor) {
        const size_t total_elems = static_cast<size_t>(g.n_outputs) * g.vocab_size;
        const uint16_t* log_ptr = nullptr;
        if (ctx.opt_mmap_ion && ctx.logits_ion.map() != nullptr) {
            ctx.logits_ion.invalidate(0, total_elems * sizeof(uint16_t));
            log_ptr = static_cast<const uint16_t*>(ctx.logits_ion.map());
        } else {
            ctx.host_bf16_out.resize(total_elems);
            ctx.logits_ion.download(ctx.host_bf16_out.data(), total_elems * sizeof(uint16_t), 0);
            log_ptr = ctx.host_bf16_out.data();
        }

        if (g.sampling_tail.valid && ctx.opt_stoch_sampling) {
            execute_bf16_sampling_chain(ctx, g, log_ptr, g.vocab_size);
        } else if (!g.sampled_rows.empty()) {
            for (const auto& sr : g.sampled_rows) {
                const uint32_t r = std::min(sr.row_idx, g.n_outputs - 1u);
                const uint16_t* row_ptr = log_ptr + static_cast<size_t>(r) * g.vocab_size;
                const uint32_t best = argmax_bf16_neon(row_ptr, g.vocab_size);
                int32_t tok = static_cast<int32_t>(best);
                if (sr.is_temp0_greedy) {
                    if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                    if (sr.logits_tensor && sr.logits_tensor != g.logits_tensor) {
                        float ml = bf16_to_f32(row_ptr[best]);
                        write_tensor_from_host(sr.logits_tensor, &ml, sizeof(float), true);
                    }
                }
                write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
            }
            ctx.stats.backend_argmax_hits += g.sampled_rows.size();
        } else {
            ctx.host_f32_out.resize(total_elems);
            bf16_to_f32_vec(log_ptr, ctx.host_f32_out.data(), total_elems);
            write_tensor_from_host(g.logits_tensor, ctx.host_f32_out.data(), total_elems * sizeof(float), /*cache_only=*/true);
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

ggml_status ShortConvRequest::run_batched_decode(bool fuse_head_here, uint32_t head_M, uint32_t head_row_start) {
    const uint32_t B = g.M;
    std::vector<std::vector<KvWriteRun>> empty_runs(domains.size());
    std::vector<uint32_t> dom_kv_buckets(domains.size(), 64u);
    std::vector<uint64_t> dom_kv_read_shift(domains.size(), 0ULL);
    std::vector<std::array<uint64_t, GqaAttentionConfig::kMaxTagStreams>> dom_aligned_shifts(domains.size());
    std::vector<std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams>> dom_sub256_offs(domains.size());

    for (size_t d = 0; d < domains.size(); ++d) {
        dom_aligned_shifts[d].fill(0ULL);
        dom_sub256_offs[d].fill(0u);
        uint32_t max_c = 0;
        const auto& dm = domains[d];
        const uint64_t base_strm = (dm.n_kv_streams > 1u && dm.k_idxs[0] >= 0)
                                       ? (static_cast<uint64_t>(dm.k_idxs[0]) / dm.max_seq)
                                       : 0ULL;
        dom_kv_read_shift[d] = base_strm * dm.kv_stream_bytes;
        if ((dom_kv_read_shift[d] & 255ULL) != 0ULL) return GGML_STATUS_FAILED;
        for (uint32_t s = 0; s < B; ++s) {
            const int64_t cell = dm.k_idxs[s];
            if (cell < 0) return GGML_STATUS_FAILED;
            const uint64_t uc = static_cast<uint64_t>(cell);
            const uint64_t strm = (dm.n_kv_streams > 1u) ? (uc / dm.max_seq) : 0ULL;
            const uint64_t local_c = (dm.n_kv_streams > 1u) ? (uc % dm.max_seq) : uc;
            if (local_c >= dm.max_seq) return GGML_STATUS_FAILED;
            if (dm.n_kv_streams > 1u && strm != base_strm + s) return GGML_STATUS_FAILED;
            max_c = std::max(max_c, static_cast<uint32_t>(local_c) + 1u);
            const uint64_t raw_shift = strm * dm.kv_stream_bytes +
                                       local_c * static_cast<uint64_t>(dm.head_dim) * 2ULL;
            dom_aligned_shifts[d][s] = raw_shift & ~255ULL;
            dom_sub256_offs[d][s] = static_cast<uint16_t>(raw_shift & 255ULL);
        }
        if (dm.kq_mask) {
            const uint32_t m_lim = std::min(dm.mask_cols, dm.max_seq);
            for (uint32_t s = 0; s < B; ++s) {
                const uint16_t* mrow = dm.mask_f16.data() + static_cast<size_t>(s) * dm.mask_cols;
                for (uint32_t c = m_lim; c > max_c; --c) {
                    float v = f16_to_f32(mrow[c - 1u]);
                    if (std::isfinite(v) && v > -1e4f) { max_c = c; break; }
                }
            }
        }
        dom_kv_buckets[d] = choose_kv_bucket(max_c, dm.max_seq, /*is_prefill=*/false);
    }

    auto hash_mix = [](uint64_t& h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    uint64_t pkey = g.structural_hash ^ 0xB47C4ED000000000ULL;
    hash_mix(pkey, B);
    hash_mix(pkey, (static_cast<uint64_t>(num_cores) << 8) | core_start);
    hash_mix(pkey, (fuse_head_here ? 1ULL : 0ULL) | (static_cast<uint64_t>(head_M) << 1) |
                       (static_cast<uint64_t>(head_row_start) << 24) |
                       (apply_embd_norm_on_npu ? (1ULL << 63) : 0ULL));
    for (size_t d = 0; d < domains.size(); ++d) {
        hash_mix(pkey, (static_cast<uint64_t>(d) << 32) | dom_kv_buckets[d]);
        hash_mix(pkey, (domains[d].n_kv_streams > 1u) ? domains[d].kv_stream_bytes : 0ULL);
        for (uint32_t s = 0; s < B; ++s) {
            hash_mix(pkey, (static_cast<uint64_t>(d) << 24) | (static_cast<uint64_t>(s) << 16) |
                               dom_sub256_offs[d][s]);
        }
    }

    const ShortConvPlanParams params{B, B, /*batched_decode=*/true, dom_kv_buckets,
                                     fuse_head_here, head_M, head_row_start,
                                     empty_runs, dom_sub256_offs};
    const auto* cached = lookup_plan(pkey, params);
    if (!cached) return GGML_STATUS_FAILED;
    const auto& plan = *cached;

    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(plan.act_total_bytes), BackendContext::ScratchPolicy::MapOnGrowth);
    ctx.ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(plan.rm_total_bytes), BackendContext::ScratchPolicy::MapOnGrowth);
    if (plan.logits_bytes > 0) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(plan.logits_bytes), BackendContext::ScratchPolicy::MapOnGrowth);
    }

    const size_t inp_bytes = static_cast<size_t>(B) * H * sizeof(uint16_t);
    uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (m_neu) {
        std::memcpy(m_neu + plan.off_hidden, full_inp_bf16.data(), inp_bytes);
        ctx.neuron_ion.flush(plan.off_hidden, inp_bytes);
    } else {
        ctx.neuron_ion.upload(full_inp_bf16.data(), inp_bytes, plan.off_hidden);
    }

    uint8_t* m_rm = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
    std::vector<uint8_t> rm_host;
    uint8_t* rm_ptr = m_rm;
    if (!rm_ptr) {
        rm_host.assign(plan.rm_total_bytes, 0);
        rm_ptr = rm_host.data();
    }
    for (size_t d = 0; d < domains.size(); ++d) {
        const auto& dm = domains[d];
        const uint32_t d_kv_bucket = dom_kv_buckets[d];
        float* cos_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_cos_offs[d]);
        float* sin_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_sin_offs[d]);
        compute_ggml_rope_cos_sin_fast(dm.rope_table, pos_host.data(), B, cos_dst, sin_dst);

        float* m_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_mask_offs[d]);
        std::fill(m_dst, m_dst + static_cast<size_t>(B) * d_kv_bucket, -1e9f);
        const uint32_t copy_c = std::min(d_kv_bucket, dm.mask_cols);
        for (uint32_t s = 0; s < B; ++s) {
            const uint16_t* src_r = dm.mask_f16.data() + static_cast<size_t>(s) * dm.mask_cols;
            float* dst_r = m_dst + static_cast<size_t>(s) * d_kv_bucket;
            for (uint32_t c = 0; c < copy_c; ++c) {
                float v = f16_to_f32(src_r[c]);
                dst_r[c] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
            }
        }
    }
    if (m_rm) {
        ctx.rope_mask_ion.flush(0, plan.rm_total_bytes);
        ctx.last_mask_kv_bucket = 0;
    } else {
        ctx.rope_mask_ion.upload(rm_host.data(), rm_host.size(), 0);
        ctx.last_mask_kv_bucket = 0;
    }

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    for (size_t d = 0; d < domains.size(); ++d) {
        req.inputs.push_back({domains[d].kv_buf->base_addr + dom_kv_read_shift[d],
                              make_tagged_addr(kDomKvReadTag[d], 0), 0});
        for (uint32_t s = 0; s < B; ++s) {
            req.inputs.push_back({domains[d].kv_buf->base_addr + dom_aligned_shifts[d][s],
                                  make_tagged_addr(kDomUnifiedWriteTags[d][s], 0), 0});
        }
    }
    if (rec_buf && first_sc && first_sc->shortconv_states_all) {
        const uint64_t sc_slot_shift = static_cast<uint64_t>(sc_rs_head) *
                                       static_cast<uint64_t>(first_sc->shortconv_states_all->nb[1]);
        req.inputs.push_back({rec_buf->base_addr + sc_slot_shift,
                              make_tagged_addr(kTagGdnConvState, 0), 0});
    }
    if (sc_w_base != 0) {
        req.inputs.push_back({sc_w_base, make_tagged_addr(16u, 0), 0});
    }
    if (plan.includes_head && head_buf) {
        req.inputs.push_back({(lm_head_f32_base != 0) ? lm_head_f32_base : head_buf->base_addr,
                              make_tagged_addr(kTagHeadWeights, 0), 0});
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    }

    plan.cmd.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    if (plan.includes_head) last_norm_ion_off = plan.off_norm;

    if (!all_hidden_bf16.empty()) {
        ctx.neuron_ion.download(all_hidden_bf16.data(),
                                static_cast<size_t>(B) * H * sizeof(uint16_t), plan.off_hidden);
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status ShortConvRequest::run_chunk(uint32_t tok_start, uint32_t cur_M, uint32_t sc_slot_idx,
                                        bool fuse_head_here, uint32_t head_M, uint32_t head_row_start) {
    const bool is_m1_decode = (cur_M == 1u);
    std::vector<std::vector<KvWriteRun>> dom_runs(domains.size());
    std::vector<uint32_t> dom_kv_buckets(domains.size(), 64u);
    std::vector<uint64_t> dom_kv_read_shift(domains.size(), 0ULL);
    std::vector<uint64_t> dom_m1_aligned_shift(domains.size(), 0ULL);
    std::vector<std::array<uint16_t, GqaAttentionConfig::kMaxTagStreams>> dom_sub256_offs(domains.size());
    for (size_t d = 0; d < domains.size(); ++d) {
        dom_sub256_offs[d].fill(0u);
        uint32_t max_c = 0;
        auto& runs = dom_runs[d];
        const int64_t c0 = domains[d].k_idxs[tok_start];
        const uint64_t kv_strm = (c0 >= 0) ? (static_cast<uint64_t>(c0) / domains[d].max_seq) : 0ULL;
        dom_kv_read_shift[d] = kv_strm * domains[d].kv_stream_bytes;
        if ((dom_kv_read_shift[d] & 255ULL) != 0ULL) return GGML_STATUS_FAILED;
        for (uint32_t t = 0; t < cur_M; ++t) {
            const int64_t cell = domains[d].k_idxs[tok_start + t];
            if (cell < 0) continue;
            const uint64_t uc = static_cast<uint64_t>(cell);
            const uint64_t strm = uc / domains[d].max_seq;
            const uint64_t local_c = uc % domains[d].max_seq;
            if (strm != kv_strm) return GGML_STATUS_FAILED;
            max_c = std::max(max_c, static_cast<uint32_t>(local_c) + 1u);
            if (is_m1_decode) {
                const uint64_t raw_shift = strm * domains[d].kv_stream_bytes +
                                           local_c * static_cast<uint64_t>(domains[d].head_dim) * 2ULL;
                dom_m1_aligned_shift[d] = raw_shift & ~255ULL;
                dom_sub256_offs[d][0] = static_cast<uint16_t>(raw_shift & 255ULL);
            } else {
                if (!runs.empty() &&
                    runs.back().tok_start + runs.back().tok_len == t &&
                    runs.back().cell_offset + runs.back().tok_len == local_c) {
                    runs.back().tok_len++;
                } else {
                    runs.push_back(KvWriteRun{t, 1u, local_c});
                }
            }
        }
        if (domains[d].kq_mask) {
            const uint32_t m_lim = std::min(domains[d].mask_cols, domains[d].max_seq);
            for (uint32_t t = 0; t < cur_M; ++t) {
                const uint16_t* mrow = domains[d].mask_f16.data() + static_cast<size_t>(tok_start + t) * domains[d].mask_cols;
                for (uint32_t c = m_lim; c > max_c; --c) {
                    float v = f16_to_f32(mrow[c - 1u]);
                    if (std::isfinite(v) && v > -1e4f) { max_c = c; break; }
                }
            }
        }
        dom_kv_buckets[d] = choose_kv_bucket(max_c, domains[d].max_seq, !is_m1_decode);
    }

    auto hash_mix = [](uint64_t& h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    uint64_t pkey = g.structural_hash;
    hash_mix(pkey, cur_M);
    hash_mix(pkey, (static_cast<uint64_t>(num_cores) << 8) | core_start);
    hash_mix(pkey, (fuse_head_here ? 1ULL : 0ULL) | (static_cast<uint64_t>(head_M) << 1) |
                       (static_cast<uint64_t>(head_row_start) << 24) |
                       (apply_embd_norm_on_npu ? (1ULL << 63) : 0ULL));
    for (size_t d = 0; d < domains.size(); ++d) {
        hash_mix(pkey, (static_cast<uint64_t>(d) << 32) | dom_kv_buckets[d]);
    }
    if (is_m1_decode) {
        for (size_t d = 0; d < domains.size(); ++d) {
            hash_mix(pkey, (static_cast<uint64_t>(d) << 16) | dom_sub256_offs[d][0]);
        }
    } else {
        for (size_t d = 0; d < dom_runs.size(); ++d) {
            hash_mix(pkey, (static_cast<uint64_t>(d) << 32) | dom_runs[d].size());
            for (const auto& r : dom_runs[d]) {
                hash_mix(pkey, (static_cast<uint64_t>(r.tok_start) << 32) | r.tok_len);
                hash_mix(pkey, r.cell_offset);
            }
        }
    }

    const ShortConvPlanParams params{cur_M, /*sc_n_seqs=*/1u, /*batched_decode=*/false, dom_kv_buckets,
                                     fuse_head_here, head_M, head_row_start,
                                     dom_runs, dom_sub256_offs};
    const auto* cached = lookup_plan(pkey, params);
    if (!cached) return GGML_STATUS_FAILED;
    const auto& plan = *cached;

    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(plan.act_total_bytes), BackendContext::ScratchPolicy::MapOnGrowth);
    ctx.ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(plan.rm_total_bytes), BackendContext::ScratchPolicy::MapOnGrowth);
    if (plan.logits_bytes > 0) {
        ctx.ensure_ion(ctx.logits_ion, static_cast<size_t>(plan.logits_bytes), BackendContext::ScratchPolicy::MapOnGrowth);
    }

    // Upload chunk input embeddings (mapped ION zero-ioctl fast path!)
    const size_t inp_bytes = static_cast<size_t>(cur_M) * H * sizeof(uint16_t);
    uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
    if (m_neu) {
        std::memcpy(m_neu + plan.off_hidden,
                    full_inp_bf16.data() + static_cast<size_t>(tok_start) * H, inp_bytes);
        ctx.neuron_ion.flush(plan.off_hidden, inp_bytes);
    } else {
        ctx.neuron_ion.upload(full_inp_bf16.data() + static_cast<size_t>(tok_start) * H,
                              inp_bytes, plan.off_hidden);
    }

    // Upload per-domain RoPE cos/sin & attention mask for this chunk
    uint8_t* m_rm = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
    std::vector<uint8_t> rm_host;
    uint8_t* rm_ptr = m_rm;
    if (!rm_ptr) {
        rm_host.assign(plan.rm_total_bytes, 0);
        rm_ptr = rm_host.data();
    }
    for (size_t d = 0; d < domains.size(); ++d) {
        const auto& dm = domains[d];
        const uint32_t d_kv_bucket = dom_kv_buckets[d];
        float* cos_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_cos_offs[d]);
        float* sin_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_sin_offs[d]);
        if ((dm.rope.mode & GGML_ROPE_TYPE_MROPE) != 0) {
            std::vector<int32_t> mpos(4u * cur_M);
            for (uint32_t plane = 0; plane < 4u; ++plane) {
                std::memcpy(mpos.data() + static_cast<size_t>(plane) * cur_M,
                            pos_host.data() + static_cast<size_t>(plane) * g.M + tok_start,
                            cur_M * sizeof(int32_t));
            }
            compute_ggml_rope_cos_sin_fast(dm.rope_table, mpos.data(), cur_M, cos_dst, sin_dst);
        } else {
            compute_ggml_rope_cos_sin_fast(dm.rope_table, pos_host.data() + tok_start, cur_M, cos_dst, sin_dst);
        }

        float* m_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_mask_offs[d]);
        std::fill(m_dst, m_dst + static_cast<size_t>(cur_M) * d_kv_bucket, -1e9f);
        const uint32_t copy_c = std::min(d_kv_bucket, dm.mask_cols);
        for (uint32_t t = 0; t < cur_M; ++t) {
            const uint16_t* src_r = dm.mask_f16.data() + static_cast<size_t>(tok_start + t) * dm.mask_cols;
            float* dst_r = m_dst + static_cast<size_t>(t) * d_kv_bucket;
            for (uint32_t c = 0; c < copy_c; ++c) {
                float v = f16_to_f32(src_r[c]);
                dst_r[c] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
            }
        }
    }
    if (m_rm) {
        ctx.rope_mask_ion.flush(0, plan.rm_total_bytes);
        ctx.last_mask_kv_bucket = 0;
    } else {
        ctx.rope_mask_ion.upload(rm_host.data(), rm_host.size(), 0);
        ctx.last_mask_kv_bucket = 0;
    }

    MultiFullnetRequest& req = ctx.launch_req;
    req.reset_keep_capacity();
    req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
    for (size_t d = 0; d < domains.size(); ++d) {
        req.inputs.push_back({domains[d].kv_buf->base_addr + dom_kv_read_shift[d],
                              make_tagged_addr(kDomKvReadTag[d], 0), 0});
        if (is_m1_decode) {
            req.inputs.push_back({domains[d].kv_buf->base_addr + dom_m1_aligned_shift[d],
                                  make_tagged_addr(kDomKvWriteTag[d], 0), 0});
        }
    }
    if (rec_buf && first_sc && first_sc->shortconv_states_all) {
        const uint64_t sc_slot_shift = static_cast<uint64_t>(sc_slot_idx) *
                                       static_cast<uint64_t>(first_sc->shortconv_states_all->nb[1]);
        if ((sc_slot_shift & 255ULL) != 0ULL) return GGML_STATUS_FAILED;
        req.inputs.push_back({rec_buf->base_addr + sc_slot_shift,
                              make_tagged_addr(kTagGdnConvState, 0), 0});
    }
    if (sc_w_base != 0) {
        req.inputs.push_back({sc_w_base, make_tagged_addr(16u, 0), 0});
    }
    if (plan.includes_head && head_buf) {
        req.inputs.push_back({(lm_head_f32_base != 0) ? lm_head_f32_base : head_buf->base_addr,
                              make_tagged_addr(kTagHeadWeights, 0), 0});
        req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
    }

    plan.cmd.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    if (plan.includes_head) last_norm_ion_off = plan.off_norm;

    if (!all_hidden_bf16.empty()) {
        ctx.neuron_ion.download(all_hidden_bf16.data() + static_cast<size_t>(tok_start) * H,
                                static_cast<size_t>(cur_M) * H * sizeof(uint16_t), plan.off_hidden);
    }
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
