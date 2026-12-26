#include "sequence.hpp"
#include "recurrent_move.hpp"

namespace cv84x6::backend {

detail::DecodeRows compact_decode_rows(const BackendContext& ctx, uint32_t batch, uint32_t streams,
                                       uint32_t max_seq, uint32_t cols, bool mapped, uint32_t slices,
                                       bool shifted) {
    if (streams != 1 || !cols ||
        (batch == 1 && !shifted && (!mapped || !detail::displaced_slice(ctx.host_kv_rows_buf.data(), cols))) ||
        env_flag("CV84X6_NO_COMPACT_KV")) return {};
    return detail::DecodeRows::make(batch, max_seq, ctx.host_kidxs_buf.data(),
                                    ctx.host_mask_f16.data(), cols,
                                    mapped ? ctx.host_kv_rows_buf.data() : nullptr, slices);
}

uint32_t choose_kv_bucket(uint32_t max_pos_plus_1, uint32_t max_seq, bool is_prefill) {
    uint32_t need = std::max<uint32_t>(64u, align_up(max_pos_plus_1, 64u));
    if (is_prefill) {
        // Fine-grained 256-aligned prefill KV buckets eliminate 25-33% wasted masked attention
        // (e.g. chunk at pos 1024..1535 runs at kv=1536 instead of 2048!).
        uint32_t b = (need <= 64u) ? 64u : (need <= 128u) ? 128u : align_up(need, 256u);
        return std::min(b, align_up(max_seq, 64u));
    }
    // Power-of-2 buckets up to 1024, then 512-aligned above 1024:
    // keeps JIT bucket churn minimal (1 bucket covers 512 decode steps) while avoiding
    // the 2048 -> 4096 jump that wastes 37.5% KV bandwidth at 2K context!
    if (need <= 1024u) {
        uint32_t b = 64u;
        while (b < need) b *= 2u;
        return std::min(b, align_up(max_seq, 64u));
    }
    return std::min(align_up(need, 512u), align_up(max_seq, 64u));
}

uint32_t choose_prefill_chunk(const MatchedLlmGraph& g) {
    // Structural chunk selection:
    // - Hybrid GDN graphs (O(M) linear attention + state load/store amortization) prefer 512-token chunks.
    // - Pure Full-Attention graphs (O(M * kv) quadratic attention + LMEM tm=256 fit) run faster at 256-token chunks!
    bool has_gdn = false;
    for (const auto& l : g.layers) {
        if (l.is_gdn) { has_gdn = true; break; }
    }
    const uint32_t cap = has_gdn ? 512u : 256u;
    return std::min<uint32_t>(g.M, cap);
}

// With several live slots the scheduler may split a short prompt around
// someone else's decode. Select by capacity, not by the number of active
// slots in this particular graph. A late arrival can have a graph of its own.
bool consistent_short_gdn(const MatchedLlmGraph& g) {
    if (std::getenv("CV84X6_GDN_SERIAL_SHORT")) return env_flag("CV84X6_GDN_SERIAL_SHORT");
    // A pooled embedding has no interleaved decode. Increasing slot
    // capacity must not change a 9..32 token request from WY to recurrent
    // evaluation, which rounds its state after each token.
    if (g.embedding_output) return false;
    for (const auto& l : g.layers) {
        if (l.is_gdn)
            return !l.gdn_is_replay && l.gdn_ssm_states_all && l.gdn_ssm_states_all->ne[1] > 1;
    }
    return false;
}

// Apply the same recurrent permutation to S, convolution history, optional
// replay tensors and the embedding convolution. The normal decode path with
// rows already in place allocates nothing and submits nothing.
bool sync_recurrent_states(BackendContext& ctx, BareRuntime& rt, BufferContext& buf, const MatchedLlmGraph& g,
                           const MatchedLlmLayer& first, uint32_t rows, uint64_t conv_pitch, bool replay,
                           uint64_t ple_pitch) {
    uint32_t count = 0;
    if (!first.gdn_rs_in_place && ctx.has_prestaged_scopy) {
        count = static_cast<uint32_t>(ctx.host_scopy_buf.size());
        ctx.has_prestaged_scopy = false;
        if (count > rows) return false;
    } else if (!first.gdn_rs_in_place && first.gdn_s_copy) {
        if (first.gdn_s_copy->ne[0] < 0 || first.gdn_s_copy->ne[0] > rows) return false;
        count = static_cast<uint32_t>(first.gdn_s_copy->ne[0]);
        ctx.host_scopy_buf.resize(count);
        if (count && !read_tensor_to_host(first.gdn_s_copy, ctx.host_scopy_buf.data(),
                                          size_t(count) * sizeof(int32_t))) return false;
    }
    if (!count && first.gdn_rs_zero < 0) {
        // Synthetic graphs without build_rs may start from cell zero.
        // A physical cell number never licenses clearing other live slots.
        if (!replay && !first.gdn_s_copy && rows == 1 && ctx.host_kidxs_buf[0] == 0) {
            buf.gdn_conv4_shadow.zero();
            if (ple_pitch) buf.ple_conv_shadow.zero();
        }
        return true;
    }
    const detail::RecurrentMove move(rows, first.gdn_rs_zero, first.gdn_rs_head, ctx.host_scopy_buf.data(), count);
    if (move.writes.empty()) return true;
    MultiCoreCmdBuffer cmd(rt.topology());
    cmd.emit_all_cores_barrier(0x18);
    const bool packed = !env_flag("CV84X6_GDN_FP32_STATE");
    auto tensor = [&](const ggml_tensor* t, bool half = false) {
        const uint64_t pitch = t->nb[1];
        move.emit(cmd, 4, buf.offset_of(t), buf.ion.size(), pitch, half ? pitch / 2 : pitch);
    };
    uint64_t conv_offset = 0;
    for (const auto& layer : g.layers) {
        if (!layer.is_gdn) continue;
        tensor(layer.gdn_ssm_states_all, packed);
        if (replay) {
            tensor(layer.gdn_conv_states_all);
            tensor(layer.gdn_spk);
            tensor(layer.gdn_spv);
            tensor(layer.gdn_spgb);
        } else {
            move.emit(cmd, 5, conv_offset, buf.gdn_conv4_shadow.size(), conv_pitch, conv_pitch);
            conv_offset += rows * conv_pitch;
        }
    }
    if (ple_pitch) move.emit(cmd, 6, 0, buf.ple_conv_shadow.size(), ple_pitch, ple_pitch);
    cmd.emit_all_cores_barrier(0x19);
    cmd.finalize();
    const auto program = detail::StaticProgram::upload(rt, cmd, ctx.opt_mmap_ion);
    MultiFullnetRequest req;
    req.inputs.push_back({buf.ion.device_addr(), make_tagged_addr(4, 0), 0});
    if (!replay) req.inputs.push_back({buf.gdn_conv4_shadow.device_addr(), make_tagged_addr(5, 0), 0});
    if (ple_pitch) req.inputs.push_back({buf.ple_conv_shadow.device_addr(), make_tagged_addr(6, 0), 0});
    program.fill_request(req);
    rt.launch_sync(req);
    ctx.stats.multi_fullnet_launches++;
    return true;
}

bool RecurrentBatch::prepare(BackendContext& ctx, BareRuntime* rt, BufferContext* rec_buf, const MatchedLlmGraph& g,
                             const MatchedLlmLayer* first_gdn, size_t n_gdn_layers, uint32_t gdn_conv_dim) {
    if (!n_gdn_layers) return true;
    if (!first_gdn || !rec_buf) return false;
    gdn_is_replay = first_gdn->gdn_is_replay;
    gdn_replay_keep = gdn_is_replay && first_gdn->gdn_replay_keep;
    gdn_replay_n_pend = gdn_is_replay ? first_gdn->gdn_replay_n_pend : 0u;
    gdn_n_seqs = first_gdn->gdn_n_seqs;
    gdn_rs_head = first_gdn->gdn_rs_head;
    const uint32_t gdn_n_rows = static_cast<uint32_t>(std::max<int64_t>(1, first_gdn->gdn_ssm_states_all->ne[1]));
    gdn_rec_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_ssm_states_all->nb[1]);
    if (!gdn_n_seqs || gdn_n_seqs > gdn_n_rows || gdn_rs_head > gdn_n_rows - gdn_n_seqs) return false;

    if (gdn_is_replay) {
        if (!first_gdn->gdn_spk || !first_gdn->gdn_spv || !first_gdn->gdn_spgb || !first_gdn->gdn_rep_n) {
            return false;
        }
        if (gdn_n_seqs > GqaAttentionConfig::kMaxTagStreams) return false;
        ctx.host_rep_n_buf.resize(gdn_n_seqs);
        if (!read_tensor_to_host(first_gdn->gdn_rep_n, ctx.host_rep_n_buf.data(),
                                 gdn_n_seqs * sizeof(int32_t))) {
            return false;
        }
        for (uint32_t s = 0; s < gdn_n_seqs; ++s) {
            if (ctx.host_rep_n_buf[s] < 0 ||
                static_cast<uint32_t>(ctx.host_rep_n_buf[s]) > gdn_replay_n_pend) {
                return false;
            }
            gdn_replay_n_rep[s] = static_cast<uint32_t>(ctx.host_rep_n_buf[s]);
        }
        gdn_conv4_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_conv_states_all->nb[1]);
        gdn_spk_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_spk->nb[1]);
        gdn_spv_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_spv->nb[1]);
        gdn_spgb_slot_bytes = static_cast<uint64_t>(first_gdn->gdn_spgb->nb[1]);
        gdn_conv4_base = rec_buf->base_addr;
        {
            std::lock_guard<std::mutex> lk(rec_buf->mu);
            if (ctx.opt_mmap_ion && !rec_buf->ion.is_mapped()) {
                rec_buf->ion.map();
            }
            for (const auto& l : g.layers) {
                if (!l.is_gdn) continue;
                if (!l.gdn_is_replay || l.gdn_replay_keep != gdn_replay_keep ||
                    l.gdn_replay_n_pend != gdn_replay_n_pend || l.gdn_n_seqs != gdn_n_seqs ||
                    !l.gdn_spk || !l.gdn_spv || !l.gdn_spgb ||
                    l.gdn_spk->nb[1] != gdn_spk_slot_bytes || l.gdn_spv->nb[1] != gdn_spv_slot_bytes ||
                    l.gdn_spgb->nb[1] != gdn_spgb_slot_bytes) return false;
                gdn_conv4_layer_offs.push_back(rec_buf->offset_of(l.gdn_conv_states_all));
                if (!env_flag("CV84X6_GDN_FP32_STATE")) {
                    const uint64_t s_boff = rec_buf->offset_of(l.gdn_ssm_states_all);
                    if (rec_buf->gdn_rec_layouts.find(s_boff) == rec_buf->gdn_rec_layouts.end()) {
                        GdnRecTensorLayout grl;
                        grl.base_off = s_boff;
                        grl.r_row_bytes = gdn_rec_slot_bytes;
                        grl.end_off = s_boff + static_cast<uint64_t>(gdn_n_rows) * gdn_rec_slot_bytes;
                        grl.n_rows = gdn_n_rows;
                        rec_buf->gdn_rec_layouts[s_boff] = grl;
                    }
                }
            }
        }
    } else {
        gdn_conv4_slot_bytes = align_up_sz(4ULL * gdn_conv_dim * sizeof(float), 4096u);
        const size_t per_layer_conv4 = static_cast<size_t>(gdn_n_rows) * gdn_conv4_slot_bytes;
        const size_t total_conv4 = n_gdn_layers * per_layer_conv4;

        std::lock_guard<std::mutex> lk(rec_buf->mu);
        if (ctx.opt_mmap_ion && !rec_buf->ion.is_mapped()) {
            rec_buf->ion.map();
        }
        if (!rec_buf->gdn_conv4_shadow.valid() || rec_buf->gdn_conv4_shadow.size() < total_conv4) {
            rec_buf->gdn_conv4_shadow = rt->alloc_ion(total_conv4);
            if (ctx.opt_mmap_ion) rec_buf->gdn_conv4_shadow.map();
            rec_buf->gdn_conv4_shadow.zero();
        } else if (ctx.opt_mmap_ion && !rec_buf->gdn_conv4_shadow.is_mapped()) {
            rec_buf->gdn_conv4_shadow.map();
        }
        gdn_conv4_base = rec_buf->gdn_conv4_shadow.device_addr();
        size_t gi = 0;
        for (const auto& l : g.layers) {
            if (l.is_gdn) {
                uint64_t off = gi * per_layer_conv4;
                gdn_conv4_layer_offs.push_back(off);
                const uint64_t r_boff = rec_buf->offset_of(l.gdn_conv_states_all);
                rec_buf->gdn_conv4_offsets[r_boff] = off;
                if (rec_buf->gdn_conv_layouts.find(r_boff) == rec_buf->gdn_conv_layouts.end()) {
                    GdnConvTensorLayout gcl;
                    gcl.base_off = r_boff;
                    gcl.r_row_bytes = static_cast<uint64_t>(l.gdn_conv_states_all->nb[1]);
                    gcl.end_off = r_boff + static_cast<uint64_t>(gdn_n_rows) * gcl.r_row_bytes;
                    gcl.shadow_base_off = off;
                    gcl.shadow_slot_bytes = gdn_conv4_slot_bytes;
                    gcl.conv_dim = gdn_conv_dim;
                    gcl.n_rows = gdn_n_rows;
                    rec_buf->gdn_conv_layouts[r_boff] = gcl;
                }
                if (!env_flag("CV84X6_GDN_FP32_STATE")) {
                    const uint64_t s_boff = rec_buf->offset_of(l.gdn_ssm_states_all);
                    if (rec_buf->gdn_rec_layouts.find(s_boff) == rec_buf->gdn_rec_layouts.end()) {
                        GdnRecTensorLayout grl;
                        grl.base_off = s_boff;
                        grl.r_row_bytes = gdn_rec_slot_bytes;
                        grl.end_off = s_boff + static_cast<uint64_t>(gdn_n_rows) * gdn_rec_slot_bytes;
                        grl.n_rows = gdn_n_rows;
                        rec_buf->gdn_rec_layouts[s_boff] = grl;
                    }
                }
                ++gi;
            }
        }
    }

    if (!sync_recurrent_states(ctx, *rt, *rec_buf, g, *first_gdn, gdn_n_rows,
                               gdn_conv4_slot_bytes, gdn_is_replay)) return false;
    return true;
}

bool RecurrentBatch::prepare_shortconv(BackendContext& ctx, BareRuntime* rt, BufferContext* rec_buf,
                                       const MatchedLlmGraph& g, const MatchedLlmLayer* first_shortconv,
                                       size_t n_shortconv_layers) {
    if (!n_shortconv_layers) return true;
    if (!first_shortconv) return false;
    sc_n_seqs = first_shortconv->shortconv_n_seqs;
    sc_rs_head = first_shortconv->shortconv_rs_head;
    if (!first_shortconv->shortconv_states_all) {
        has_shortconv_state = false;
        sc_slot_bytes = 0;
        for (const auto& l : g.layers) {
            if (!l.is_shortconv) continue;
            if (l.shortconv_states_all != nullptr || l.shortconv_n_seqs != sc_n_seqs) return false;
        }
        return true;
    }
    if (!rec_buf) return false;
    has_shortconv_state = true;
    const uint32_t total_cells = static_cast<uint32_t>(std::max<int64_t>(1, first_shortconv->shortconv_states_all->ne[1]));
    sc_slot_bytes = static_cast<uint64_t>(first_shortconv->shortconv_states_all->nb[1]);
    if (!sc_n_seqs || sc_n_seqs > total_cells || sc_rs_head > total_cells - sc_n_seqs ||
        (sc_slot_bytes % 256ULL) != 0ULL) {
        return false;
    }
    for (const auto& l : g.layers) {
        if (!l.is_shortconv) continue;
        if (!l.shortconv_states_all ||
            l.shortconv_states_all->buffer != first_shortconv->shortconv_states_all->buffer ||
            l.shortconv_n_seqs != sc_n_seqs || l.shortconv_rs_head != sc_rs_head ||
            static_cast<uint64_t>(l.shortconv_states_all->nb[1]) != sc_slot_bytes) {
            return false;
        }
    }

    uint32_t scopy_cnt = 0;
    if (!first_shortconv->shortconv_rs_in_place && ctx.has_prestaged_scopy) {
        scopy_cnt = static_cast<uint32_t>(ctx.host_scopy_buf.size());
        ctx.has_prestaged_scopy = false;
        if (scopy_cnt > total_cells) return false;
    } else if (!first_shortconv->shortconv_rs_in_place && first_shortconv->shortconv_s_copy) {
        if (first_shortconv->shortconv_s_copy->ne[0] < 0 ||
            first_shortconv->shortconv_s_copy->ne[0] > static_cast<int64_t>(total_cells)) {
            return false;
        }
        scopy_cnt = static_cast<uint32_t>(first_shortconv->shortconv_s_copy->ne[0]);
        ctx.host_scopy_buf.resize(scopy_cnt);
        if (scopy_cnt > 0 &&
            !read_tensor_to_host(first_shortconv->shortconv_s_copy, ctx.host_scopy_buf.data(),
                                 static_cast<size_t>(scopy_cnt) * sizeof(int32_t))) {
            return false;
        }
    }

    int32_t zero_row = first_shortconv->shortconv_rs_zero;
    if (!scopy_cnt && zero_row < 0 && !first_shortconv->shortconv_s_copy && total_cells == 1u &&
        !ctx.host_kidxs_buf.empty() && ctx.host_kidxs_buf[0] == 0) {
        zero_row = 0;
    }
    if (scopy_cnt > 0 || zero_row >= 0) {
        const detail::RecurrentMove move(total_cells, zero_row, sc_rs_head, ctx.host_scopy_buf.data(), scopy_cnt);
        if (!move.writes.empty()) {
            MultiCoreCmdBuffer mcmd(rt->topology());
            mcmd.emit_all_cores_barrier(0x18);
            for (const auto& l : g.layers) {
                if (!l.is_shortconv || !l.shortconv_states_all) continue;
                const uint64_t pitch = static_cast<uint64_t>(l.shortconv_states_all->nb[1]);
                move.emit(mcmd, 4, rec_buf->offset_of(l.shortconv_states_all),
                          rec_buf->ion.size(), pitch, pitch);
            }
            mcmd.emit_all_cores_barrier(0x19);
            mcmd.finalize();
            const auto program = detail::StaticProgram::upload(*rt, mcmd, ctx.opt_mmap_ion);
            MultiFullnetRequest mreq;
            mreq.inputs.push_back({rec_buf->ion.device_addr(), make_tagged_addr(4, 0), 0});
            program.fill_request(mreq);
            rt->launch_sync(mreq);
            ctx.stats.multi_fullnet_launches++;
        }
    }
    return true;
}

void RecurrentBatch::bind_pending(MultiFullnetRequest& req) const {
    if (!gdn_is_replay) return;
    auto bind = [&](uint8_t tag, uint64_t stride) {
        req.inputs.push_back({gdn_conv4_base + gdn_rs_head * stride, make_tagged_addr(tag, 0), 0});
    };
    bind(kTagGdnSpk, gdn_spk_slot_bytes);
    bind(kTagGdnSpv, gdn_spv_slot_bytes);
    bind(kTagGdnSpgb, gdn_spgb_slot_bytes);
}

} // namespace cv84x6::backend
