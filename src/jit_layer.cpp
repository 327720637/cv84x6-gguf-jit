#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_bidir_shortconv.hpp"
#include "layer_bindings.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6 {

NeuronLayout plan_neuron_layout(uint32_t max_M, uint32_t hidden_size, uint32_t ffn_size,
                                uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                bool attn_output_gate,
                                uint32_t gdn_num_k_heads, uint32_t gdn_num_v_heads,
                                uint32_t gdn_head_dim,
                                bool allocate_gate_up,
                                bool separate_attn_gate,
                                uint32_t ple_dim,
                                uint32_t ple_n_layers,
                                bool allocate_shortconv,
                                bool fused_qkv) {
    NeuronLayout l;
    uint64_t cur = 0;
    auto alloc_bf16 = [&](uint64_t elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
        return off;
    };
    auto alloc_f32 = [&](uint64_t elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(elems * 4ULL), 4096u);
        return off;
    };
    const uint64_t q_dim = static_cast<uint64_t>(n_heads) * head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(n_kv_heads) * head_dim;
    uint64_t q_proj_dim = (attn_output_gate && !separate_attn_gate) ? (q_dim * 2ULL) : q_dim;
    if (fused_qkv) {
        q_proj_dim = std::max<uint64_t>(q_proj_dim, q_dim + 2ULL * kv_dim);
    }
    const uint64_t gdn_key_dim = static_cast<uint64_t>(gdn_num_k_heads) * gdn_head_dim;
    const uint64_t gdn_val_dim = static_cast<uint64_t>(gdn_num_v_heads) * gdn_head_dim;
    const uint64_t gdn_conv_dim = 2ULL * gdn_key_dim + gdn_val_dim;
    const uint64_t attn_out_dim = std::max<uint64_t>(
        {q_dim, gdn_val_dim, allocate_shortconv ? static_cast<uint64_t>(hidden_size) : uint64_t{0}});

    l.hidden = alloc_bf16(static_cast<uint64_t>(max_M) * hidden_size);
    l.norm = alloc_bf16(static_cast<uint64_t>(max_M) * hidden_size);
    l.q = alloc_bf16(static_cast<uint64_t>(max_M) * q_proj_dim);
    if (separate_attn_gate) {
        l.attn_gate = alloc_bf16(static_cast<uint64_t>(max_M) * q_dim);
    }
    l.k = alloc_bf16(static_cast<uint64_t>(max_M) * kv_dim);
    l.v = alloc_bf16(static_cast<uint64_t>(max_M) * kv_dim);
    l.attn_out = alloc_bf16(static_cast<uint64_t>(max_M) * attn_out_dim);
    l.proj_tmp = alloc_bf16(static_cast<uint64_t>(max_M) * hidden_size);
    if (allocate_gate_up) {
        l.gate = alloc_bf16(static_cast<uint64_t>(max_M) * ffn_size);
        l.up = alloc_bf16(static_cast<uint64_t>(max_M) * ffn_size);
    }
    l.swiglu = alloc_bf16(static_cast<uint64_t>(max_M) * ffn_size);

    if (gdn_conv_dim > 0) {
        // Prepend the three BF16 history rows to the projection. The
        // convolution reads the result in place, so it needs no copy of M
        // full rows. Keep the projection start page-aligned.
        const auto prefix = align_up_sz(3u * gdn_conv_dim * 2, 4096u);
        l.gdn_qkv = alloc_bf16(prefix / 2 + uint64_t(max_M) * gdn_conv_dim) + prefix;
        l.gdn_conv_buf = l.gdn_qkv - 3u * gdn_conv_dim * 2;
        l.gdn_z = alloc_bf16(static_cast<uint64_t>(max_M) * gdn_val_dim);
        l.gdn_alpha = alloc_bf16(static_cast<uint64_t>(max_M) * gdn_num_v_heads);
        l.gdn_beta = alloc_bf16(static_cast<uint64_t>(max_M) * gdn_num_v_heads);
        l.gdn_qkv_act = alloc_f32(static_cast<uint64_t>(max_M) * gdn_conv_dim);
        l.gdn_gb_buf = alloc_f32(static_cast<uint64_t>(2u * max_M) * gdn_num_v_heads);
        l.gdn_o_buf = alloc_f32(static_cast<uint64_t>(max_M) * gdn_val_dim);
        auto wy_layout = plan_gdn_wy_const_layout(kGdnWyChunkSize);
        l.gdn_wy_const = cur;
        cur += align_up_sz(static_cast<size_t>(wy_layout.total_bytes), 4096u);
    }

    if (ple_dim > 0 && ple_n_layers > 0) {
        const uint64_t ple_total = static_cast<uint64_t>(ple_n_layers) * ple_dim;
        l.ple_tok_embd = alloc_bf16(static_cast<uint64_t>(max_M) * ple_total);
        l.ple_inp = alloc_bf16(static_cast<uint64_t>(max_M) * ple_total);
        l.ple_gate = alloc_bf16(static_cast<uint64_t>(max_M) * ple_dim);
    }

    if (allocate_shortconv) {
        l.shortconv_bcx = alloc_bf16(static_cast<uint64_t>(max_M) * 3ULL * hidden_size);
    }

    if (max_M <= 8u && n_kv_heads > 0u && n_kv_heads < kCoreNum && (n_heads % n_kv_heads) == 0u) {
        const uint32_t gqa = n_heads / n_kv_heads;
        const uint64_t o_bytes = align_up_sz(static_cast<size_t>(gqa) * head_dim * sizeof(float), 64u);
        const uint64_t m_bytes = align_up_sz(static_cast<size_t>(gqa) * sizeof(float), 64u);
        const uint64_t shard_stride = align_up_sz(static_cast<size_t>(o_bytes + 2ULL * m_bytes), 256u);
        l.fa_splitk = cur;
        cur += align_up_sz(static_cast<size_t>(kCoreNum * shard_stride), 4096u);
    }

    l.total_bytes = cur;
    return l;
}

RopeMaskLayout plan_rope_mask_layout(uint32_t M, uint32_t head_dim, uint32_t kv_bucket,
                                     bool causal_suffix, uint32_t index_streams) {
    RopeMaskLayout l;
    uint64_t cur = 0;
    auto alloc = [&](uint64_t f32_elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(f32_elems * 4ULL), 256u);
        return off;
    };
    l.cos_off = alloc(static_cast<uint64_t>(M) * (head_dim / 2u));
    l.sin_off = alloc(static_cast<uint64_t>(M) * (head_dim / 2u));
    l.diagonal_mask = causal_suffix && GqaAttentionConfig::can_tile_mask(M, kv_bucket);
    constexpr auto tile = GqaAttentionConfig::kMaskTile;
    l.mask_off = alloc(l.diagonal_mask ? tile * tile : static_cast<uint64_t>(M) * kv_bucket);
    if (index_streams) l.kv_rows_off = alloc(static_cast<uint64_t>(index_streams) * kv_bucket);
    l.total_bytes = align_up_sz(static_cast<size_t>(cur), 4096u);
    return l;
}

// A native BF16 projection uses the same patch role and slot as its DQ2
// counterpart, but without a scale table. Keep the barrier schedule identical.
template<class Next>
static auto layer_projection(MultiCoreCmdBuffer& cmd, const TransformerLayerConfig& cfg, Next next_msg,
                             C2cProjection* exchange = nullptr) {
    return [&cmd, &cfg, next_msg, exchange](uint32_t K, uint32_t N, uint32_t bits, uint16_t sym_zp,
                                  uint64_t in_off, uint64_t out_off, uint64_t w_off, uint64_t q_off,
                                  uint32_t slot_id, bool end_barrier, uint8_t w_tag = kTagLayerWeights) {
        auto setup = [&](auto& mm) {
            mm.M = cfg.M;
            mm.K = K;
            mm.N = N;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = in_off;
            mm.tag_output = kTagActNeuron;
            mm.offset_output = out_off;
            mm.tag_weight = w_tag;
            mm.offset_weight = w_off;
            mm.patch_slot_id = slot_id;
            mm.emit_barriers = false;
        };
        if (bits == 16u) {
            Bf16MatMulConfig mm;
            setup(mm);
            if ((cfg.quant.half_pair_slots >> slot_id) & 1u) {
                mm.K = 2 * K;
                mm.repeat_input = true;
            }
            emit_bf16_matmul_4core(cmd, mm);
        } else {
            Dq2MatMulConfig mm;
            setup(mm);
            mm.group_size = cfg.quant.group_size;
            mm.weight_bits = bits;
            mm.weight_signed = false;
            mm.sym_zp_bf16 = sym_zp;
            mm.tag_scale_zp = kTagLayerWeights;
            mm.offset_scale_zp = q_off;
            mm.allow_k_outer_resident_y = cfg.use_k_outer_resident_y;
            const auto streams = std::max({cfg.gdn_n_seqs, cfg.shortconv_n_seqs, cfg.fa_n_streams});
            if (streams > 1 && cfg.M % streams == 0)
                mm.rows_per_sequence = cfg.M / streams;
            const bool output = slot_id == kSlotGdnOutProj || slot_id == kSlotDownProj ||
                                (slot_id == kSlotOProj && !cfg.has_o_bias);
            emit_dq2_matmul_4core(cmd, mm, output ? exchange : nullptr);
        }
        if (end_barrier) cmd.emit_all_cores_barrier(next_msg());
    };
}

template<class Next>
static void emit_layer_inputs(MultiCoreCmdBuffer& cmd, const TransformerLayerConfig& cfg, Next next_msg,
                              C2cProjection* exchange = nullptr) {
    const uint32_t q_dim = cfg.n_heads * cfg.head_dim;
    const bool sep_gate = cfg.attn_output_gate && cfg.attn_output_gate_separate;
    const uint32_t q_proj_dim = (cfg.attn_output_gate && !sep_gate) ? (q_dim * 2u) : q_dim;
    const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;
    const uint32_t gdn_key_dim = cfg.gdn_num_k_heads * cfg.gdn_head_dim;
    const uint32_t gdn_val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_dim;
    const uint32_t gdn_conv_dim = 2u * gdn_key_dim + gdn_val_dim;

    // Initial 4-core barrier ensures clean start across all cores (skipped when previous layer ended with barrier)
    if (!cfg.skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 1. Input RMSNorm (or fused previous-layer ResidualAdd 2 + Input RMSNorm!): hidden (+ proj_tmp) -> norm
    if (cfg.fuse_input_res_norm) {
        if (cfg.has_prev_ffn_post_norm) {
            RmsNormConfig rn;
            rn.M = cfg.M;
            rn.hidden = cfg.hidden_size;
            rn.eps = (cfg.prev_ffn_post_norm_eps > 0.0f) ? cfg.prev_ffn_post_norm_eps : cfg.rms_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = cfg.neuron.proj_tmp;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = cfg.weights.prev_ffn_post_norm_w;
            rn.tag_output = kTagActNeuron;
            rn.offset_output = cfg.neuron.proj_tmp;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, rn);
        }
        ResidualRmsNormConfig rrn;
        rrn.M = cfg.M;
        rrn.hidden = cfg.hidden_size;
        rrn.eps = cfg.rms_eps;
        rrn.tag_a = kTagActNeuron;
        rrn.tag_b = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.tag_hidden_out = kTagActNeuron;
        rrn.tag_norm_out = kTagActNeuron;
        rrn.offset_a = cfg.neuron.hidden;
        rrn.offset_b = cfg.neuron.proj_tmp;
        rrn.offset_weight = cfg.weights.attn_norm_w;
        rrn.offset_hidden_out = cfg.neuron.hidden;
        rrn.offset_norm_out = cfg.neuron.norm;
        rrn.weight_role = PatchRole::Weight;
        rrn.patch_slot_id = kSlotAttnNormW;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = next_msg();
        emit_residual_rmsnorm_4core(cmd, rrn);
    } else {
        RmsNormConfig rn;
        rn.M = cfg.M;
        rn.hidden = cfg.hidden_size;
        rn.eps = cfg.rms_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = cfg.neuron.hidden;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = cfg.weights.attn_norm_w;
        rn.tag_output = kTagActNeuron;
        rn.offset_output = cfg.neuron.norm;
        rn.weight_role = PatchRole::Weight;
        rn.patch_slot_id = kSlotAttnNormW;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = next_msg();
        emit_rmsnorm_4core(cmd, rn);
    }

    const auto emit_linear = layer_projection(cmd, cfg, next_msg, exchange);


    if (cfg.is_gdn) {
        // 2. GDN input projections (all read `norm` -> shared-input fused multi-projection!)
        if (cfg.use_multi_proj && cfg.quant.qkv_bits != 16u && cfg.quant.z_bits != 16u &&
            (cfg.gdn_alpha_is_bf16 || cfg.quant.alpha_bits != 16u) &&
            (cfg.gdn_beta_is_bf16 || cfg.quant.beta_bits != 16u)) {
            Dq2MultiMatMulConfig multi;
            multi.M = cfg.M;
            multi.K = cfg.hidden_size;
            multi.tag_input = kTagActNeuron;
            multi.offset_input = cfg.neuron.norm;
            multi.allow_k_outer_resident_y = cfg.use_k_outer_resident_y;
            multi.emit_barriers = false;
            multi.projs = {
                {gdn_conv_dim, cfg.quant.group_size, cfg.quant.qkv_bits, false,
                 kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                 cfg.neuron.gdn_qkv, cfg.weights.qkv_q, cfg.weights.qkv_w, kSlotGdnQkvProj,
                 false, 9, 0, 0, 0, cfg.quant.qkv_sym_zp},
                {gdn_val_dim, cfg.quant.group_size, cfg.quant.z_bits, false,
                 kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                 cfg.neuron.gdn_z, cfg.weights.z_q, cfg.weights.z_w, kSlotGdnZProj,
                 false, 9, 0, 0, 0, cfg.quant.z_sym_zp},
            };
            if (!cfg.gdn_alpha_is_bf16) {
                multi.projs.push_back(
                    {cfg.gdn_num_v_heads, cfg.quant.group_size, cfg.quant.alpha_bits, false,
                     kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                     cfg.neuron.gdn_alpha, cfg.weights.alpha_q, cfg.weights.alpha_w, kSlotGdnAlphaProj,
                     false, 9, 0, 0, 0, cfg.quant.alpha_sym_zp});
            }
            if (!cfg.gdn_beta_is_bf16) {
                multi.projs.push_back(
                    {cfg.gdn_num_v_heads, cfg.quant.group_size, cfg.quant.beta_bits, false,
                     kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                     cfg.neuron.gdn_beta, cfg.weights.beta_q, cfg.weights.beta_w, kSlotGdnBetaProj,
                     false, 9, 0, 0, 0, cfg.quant.beta_sym_zp});
            }
            emit_dq2_multi_matmul_4core(cmd, multi);
            if (cfg.gdn_alpha_is_bf16) {
                emit_linear(cfg.hidden_size, cfg.gdn_num_v_heads, 16u, 0,
                                 cfg.neuron.norm, cfg.neuron.gdn_alpha,
                                 cfg.weights.alpha_w, 0,
                                 kSlotGdnAlphaProj, /*end_barrier=*/false, cfg.gdn_aux_bf16_tag);
            }
            if (cfg.gdn_beta_is_bf16) {
                emit_linear(cfg.hidden_size, cfg.gdn_num_v_heads, 16u, 0,
                                 cfg.neuron.norm, cfg.neuron.gdn_beta,
                                 cfg.weights.beta_w, 0,
                                 kSlotGdnBetaProj, /*end_barrier=*/false, cfg.gdn_aux_bf16_tag);
            }
            cmd.emit_all_cores_barrier(next_msg());
        } else {
            emit_linear(cfg.hidden_size, gdn_conv_dim, cfg.quant.qkv_bits, cfg.quant.qkv_sym_zp,
                        cfg.neuron.norm, cfg.neuron.gdn_qkv,
                        cfg.weights.qkv_w, cfg.weights.qkv_q, kSlotGdnQkvProj, /*end_barrier=*/false);
            emit_linear(cfg.hidden_size, gdn_val_dim, cfg.quant.z_bits, cfg.quant.z_sym_zp,
                        cfg.neuron.norm, cfg.neuron.gdn_z,
                        cfg.weights.z_w, cfg.weights.z_q, kSlotGdnZProj, /*end_barrier=*/false);
            if (cfg.gdn_alpha_is_bf16) {
                emit_linear(cfg.hidden_size, cfg.gdn_num_v_heads, 16u, 0,
                                 cfg.neuron.norm, cfg.neuron.gdn_alpha,
                                 cfg.weights.alpha_w, 0,
                                 kSlotGdnAlphaProj, /*end_barrier=*/false, cfg.gdn_aux_bf16_tag);
            } else {
                emit_linear(cfg.hidden_size, cfg.gdn_num_v_heads, cfg.quant.alpha_bits, cfg.quant.alpha_sym_zp,
                            cfg.neuron.norm, cfg.neuron.gdn_alpha,
                            cfg.weights.alpha_w, cfg.weights.alpha_q, kSlotGdnAlphaProj, /*end_barrier=*/false);
            }
            if (cfg.gdn_beta_is_bf16) {
                emit_linear(cfg.hidden_size, cfg.gdn_num_v_heads, 16u, 0,
                                 cfg.neuron.norm, cfg.neuron.gdn_beta,
                                 cfg.weights.beta_w, 0,
                                 kSlotGdnBetaProj, /*end_barrier=*/true, cfg.gdn_aux_bf16_tag);
            } else {
                emit_linear(cfg.hidden_size, cfg.gdn_num_v_heads, cfg.quant.beta_bits, cfg.quant.beta_sym_zp,
                            cfg.neuron.norm, cfg.neuron.gdn_beta,
                            cfg.weights.beta_w, cfg.weights.beta_q, kSlotGdnBetaProj, /*end_barrier=*/true);
            }
        }

        // 3. Full 4-core GDN Core (Conv1d + SiLU + exp(g)/beta + L2Norm + Delta Rule + RMSNormGated)
        {
            GdnCoreConfig gdn;
            gdn.M = cfg.M;
            gdn.num_k_heads = cfg.gdn_num_k_heads;
            gdn.num_v_heads = cfg.gdn_num_v_heads;
            gdn.head_dim = cfg.gdn_head_dim;
            gdn.conv_kernel = cfg.gdn_conv_kernel;
            gdn.rms_eps = cfg.rms_eps;

            gdn.tag_act = kTagActNeuron;
            gdn.offset_qkv = cfg.neuron.gdn_qkv;
            gdn.offset_z = cfg.neuron.gdn_z;
            gdn.offset_alpha = cfg.neuron.gdn_alpha;
            gdn.offset_beta = cfg.neuron.gdn_beta;
            gdn.offset_conv_buf = cfg.neuron.gdn_conv_buf;
            gdn.offset_qkv_act = cfg.neuron.gdn_qkv_act;
            gdn.offset_gb_buf = cfg.neuron.gdn_gb_buf;
            gdn.offset_o_buf = cfg.neuron.gdn_o_buf;
            gdn.offset_out = cfg.neuron.attn_out;

            gdn.tag_weights = kTagLayerWeights;
            gdn.tag_conv_w = cfg.gdn_conv_w_tag;
            gdn.offset_conv_w = cfg.weights.conv_w;
            gdn.offset_neg_a = cfg.weights.neg_a;
            gdn.offset_dt_bias = cfg.weights.dt_bias;
            gdn.offset_ssm_norm = cfg.weights.ssm_norm_w;
            gdn.slot_conv_w = kSlotGdnConvW;
            gdn.slot_neg_a = kSlotGdnNegA;
            gdn.slot_dt_bias = kSlotGdnDtBias;
            gdn.slot_ssm_norm = kSlotGdnSsmNorm;

            gdn.tag_conv_state = kTagGdnConvState;
            gdn.tag_rec_state = kTagGdnRecState;
            gdn.offset_conv_state = cfg.gdn_conv_layer_offset;
            gdn.offset_rec_state = cfg.gdn_rec_layer_offset;
            gdn.slot_conv_state = kSlotGdnConvState;
            gdn.slot_rec_state = kSlotGdnRecState;
            gdn.offset_wy_const = cfg.neuron.gdn_wy_const;
            gdn.use_chunkwise_wy = cfg.gdn_chunkwise_wy;
            gdn.serial_short = cfg.gdn_serial_short;
            gdn.n_seqs = cfg.gdn_n_seqs;
            gdn.conv_state_slot_stride = cfg.gdn_conv_slot_stride;
            gdn.rec_state_slot_stride = cfg.gdn_rec_slot_stride;
            gdn.rec_state_bf16 = cfg.gdn_rec_state_bf16;
            gdn.gdn_is_replay = cfg.gdn_is_replay;
            gdn.gdn_replay_keep = cfg.gdn_replay_keep;
            gdn.gdn_replay_n_pend = cfg.gdn_replay_n_pend;
            for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
                gdn.gdn_replay_n_rep[s] = cfg.gdn_replay_n_rep[s];
            }
            gdn.tag_replay_spk = kTagGdnSpk;
            gdn.tag_replay_spv = kTagGdnSpv;
            gdn.tag_replay_spgb = kTagGdnSpgb;
            gdn.offset_spk = cfg.gdn_spk_layer_offset;
            gdn.offset_spv = cfg.gdn_spv_layer_offset;
            gdn.offset_spgb = cfg.gdn_spgb_layer_offset;
            gdn.spk_slot_stride = cfg.gdn_spk_slot_stride;
            gdn.spv_slot_stride = cfg.gdn_spv_slot_stride;
            gdn.spgb_slot_stride = cfg.gdn_spgb_slot_stride;
            gdn.slot_spk = kSlotGdnSpk;
            gdn.slot_spv = kSlotGdnSpv;
            gdn.slot_spgb = kSlotGdnSpgb;

            gdn.emit_end_barrier = true;
            gdn.barrier_msg_id = next_msg();
            emit_gdn_core_4core(cmd, gdn);
        }

        // 4. GDN out_proj: attn_out [M, gdn_val_dim] -> proj_tmp [M, hidden]
        emit_linear(gdn_val_dim, cfg.hidden_size, cfg.quant.ssm_out_bits, cfg.quant.ssm_out_sym_zp,
                    cfg.neuron.attn_out, cfg.neuron.proj_tmp,
                    cfg.weights.ssm_out_w, cfg.weights.ssm_out_q, kSlotGdnOutProj, /*end_barrier=*/true);
    } else if (cfg.is_shortconv) {
        // 2. ShortConv in_proj: norm [M, hidden] -> shortconv_bcx [M, 3 * hidden]
        emit_linear(cfg.hidden_size, 3u * cfg.hidden_size, cfg.quant.sc_in_bits, cfg.quant.sc_in_sym_zp,
                    cfg.neuron.norm, cfg.neuron.shortconv_bcx,
                    cfg.weights.sc_in_w, cfg.weights.sc_in_q, kSlotScInProj, /*end_barrier=*/true);

        // 3. Gated Causal Short Convolution core: shortconv_bcx -> attn_out [M, hidden]
        {
            GatedShortConvConfig sc;
            sc.hidden = cfg.hidden_size;
            sc.conv_kernel = cfg.shortconv_kernel;
            sc.n_seqs = cfg.shortconv_n_seqs;
            sc.n_seq_tokens = cfg.M / std::max<uint32_t>(1u, cfg.shortconv_n_seqs);
            sc.has_state = cfg.shortconv_has_state;
            sc.tag_act = kTagActNeuron;
            sc.offset_bcx = cfg.neuron.shortconv_bcx;
            sc.offset_out = cfg.neuron.attn_out;
            sc.tag_weights = cfg.shortconv_conv_w_tag;
            sc.offset_conv_w = cfg.weights.sc_conv_w;
            sc.conv_w_role = PatchRole::Weight;
            sc.slot_conv_w = kSlotScConvW;
            sc.tag_conv_state = kTagGdnConvState;
            sc.offset_conv_state = cfg.shortconv_state_layer_offset;
            sc.conv_state_slot_stride = cfg.shortconv_state_slot_stride;
            sc.conv_state_role = PatchRole::Custom;
            sc.slot_conv_state = kSlotScConvState;
            sc.emit_end_barrier = true;
            sc.barrier_msg_id = next_msg();
            emit_gated_shortconv_4core(cmd, sc);
        }

        // 4. ShortConv out_proj: attn_out [M, hidden] -> proj_tmp [M, hidden]
        emit_linear(cfg.hidden_size, cfg.hidden_size, cfg.quant.sc_out_bits, cfg.quant.sc_out_sym_zp,
                    cfg.neuron.attn_out, cfg.neuron.proj_tmp,
                    cfg.weights.sc_out_w, cfg.weights.sc_out_q, kSlotScOutProj, /*end_barrier=*/true);
    } else {
        // 2. Q (or interleaved [Q, Gate], or fused [Q, K, V]), optional separate Gate, and optional K, V projections
        const bool need_k = !cfg.fa_skip_kv_write && !cfg.fused_qkv;
        const bool need_v = !cfg.fa_skip_kv_write && !cfg.k_eq_v && !cfg.fused_qkv;
        const uint32_t q_emit_dim = cfg.fused_qkv ? (q_dim + 2u * kv_dim) : q_proj_dim;
        const uint32_t gate_dim = cfg.attn_output_gate_per_head ? cfg.n_heads : q_dim;
        bool qkv_bias_fused = false;
        if (cfg.use_multi_proj && cfg.quant.q_bits != 16u &&
            (!need_k || cfg.quant.k_bits != 16u) && (!need_v || cfg.quant.v_bits != 16u) &&
            (!sep_gate || cfg.quant.attn_gate_bits != 16u)) {
            Dq2MultiMatMulConfig multi;
            multi.M = cfg.M;
            multi.K = cfg.hidden_size;
            multi.tag_input = kTagActNeuron;
            multi.offset_input = cfg.neuron.norm;
            multi.allow_k_outer_resident_y = cfg.use_k_outer_resident_y;
            multi.emit_barriers = false;
            multi.projs.push_back(
                {q_emit_dim, cfg.quant.group_size, cfg.quant.q_bits, false,
                 kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                 cfg.neuron.q, cfg.weights.q_q, cfg.weights.q_w, kSlotQProj,
                 cfg.has_q_bias, kTagLayerWeights, cfg.weights.q_b, kSlotQBias, 0, cfg.quant.q_sym_zp});
            if (need_k) {
                multi.projs.push_back(
                    {kv_dim, cfg.quant.group_size, cfg.quant.k_bits, false,
                     kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                     cfg.neuron.k, cfg.weights.k_q, cfg.weights.k_w, kSlotKProj,
                     cfg.has_k_bias, kTagLayerWeights, cfg.weights.k_b, kSlotKBias, 0, cfg.quant.k_sym_zp});
            }
            if (need_v) {
                multi.projs.push_back(
                    {kv_dim, cfg.quant.group_size, cfg.quant.v_bits, false,
                     kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                     cfg.neuron.v, cfg.weights.v_q, cfg.weights.v_w, kSlotVProj,
                     cfg.has_v_bias, kTagLayerWeights, cfg.weights.v_b, kSlotVBias, 0, cfg.quant.v_sym_zp});
            }
            if (sep_gate) {
                multi.projs.push_back(
                    {gate_dim, cfg.quant.group_size, cfg.quant.attn_gate_bits, false,
                     kTagActNeuron, kTagLayerWeights, kTagLayerWeights,
                     cfg.neuron.attn_gate, cfg.weights.attn_gate_q, cfg.weights.attn_gate_w, kSlotAttnGateProj,
                     cfg.has_attn_gate_bias, kTagLayerWeights, cfg.weights.attn_gate_b, kSlotAttnGateBias, 0,
                     cfg.quant.attn_gate_sym_zp});
            }
            emit_dq2_multi_matmul_4core(cmd, multi);
            cmd.emit_all_cores_barrier(next_msg());
            qkv_bias_fused = true;
        } else {
            emit_linear(cfg.hidden_size, q_emit_dim, cfg.quant.q_bits, cfg.quant.q_sym_zp,
                        cfg.neuron.norm, cfg.neuron.q,
                        cfg.weights.q_w, cfg.weights.q_q, kSlotQProj,
                        /*end_barrier=*/(!sep_gate && !need_k && !need_v));
            if (sep_gate) {
                emit_linear(cfg.hidden_size, gate_dim, cfg.quant.attn_gate_bits, cfg.quant.attn_gate_sym_zp,
                            cfg.neuron.norm, cfg.neuron.attn_gate,
                            cfg.weights.attn_gate_w, cfg.weights.attn_gate_q, kSlotAttnGateProj,
                            /*end_barrier=*/(!need_k && !need_v));
            }
            if (need_k) {
                emit_linear(cfg.hidden_size, kv_dim, cfg.quant.k_bits, cfg.quant.k_sym_zp,
                            cfg.neuron.norm, cfg.neuron.k,
                            cfg.weights.k_w, cfg.weights.k_q, kSlotKProj, /*end_barrier=*/!need_v);
            }
            if (need_v) {
                emit_linear(cfg.hidden_size, kv_dim, cfg.quant.v_bits, cfg.quant.v_sym_zp,
                            cfg.neuron.norm, cfg.neuron.v,
                            cfg.weights.v_w, cfg.weights.v_q, kSlotVProj, /*end_barrier=*/true);
            }
        }

        // 2b. Optional Q/Gate/K/V F32 biases (fallback when multi_proj is disabled)
        if (!qkv_bias_fused && (cfg.has_q_bias || (sep_gate && cfg.has_attn_gate_bias) ||
                                (need_k && cfg.has_k_bias) || (need_v && cfg.has_v_bias))) {
            if (cfg.has_q_bias) {
                BiasAddConfig bq;
                bq.M = cfg.M;
                bq.N = q_emit_dim;
                bq.tag_input = kTagActNeuron;
                bq.tag_output = kTagActNeuron;
                bq.tag_bias = kTagLayerWeights;
                bq.offset_input = cfg.neuron.q;
                bq.offset_output = cfg.neuron.q;
                bq.offset_bias = cfg.weights.q_b;
                bq.bias_role = PatchRole::Bias;
                bq.bias_slot_id = kSlotQBias;
                bq.emit_end_barrier = false;
                emit_bias_add_4core(cmd, bq);
            }
            if (sep_gate && cfg.has_attn_gate_bias) {
                BiasAddConfig bg;
                bg.M = cfg.M;
                bg.N = gate_dim;
                bg.tag_input = kTagActNeuron;
                bg.tag_output = kTagActNeuron;
                bg.tag_bias = kTagLayerWeights;
                bg.offset_input = cfg.neuron.attn_gate;
                bg.offset_output = cfg.neuron.attn_gate;
                bg.offset_bias = cfg.weights.attn_gate_b;
                bg.bias_role = PatchRole::Bias;
                bg.bias_slot_id = kSlotAttnGateBias;
                bg.emit_end_barrier = false;
                emit_bias_add_4core(cmd, bg);
            }
            if (need_k && cfg.has_k_bias) {
                BiasAddConfig bk;
                bk.M = cfg.M;
                bk.N = kv_dim;
                bk.tag_input = kTagActNeuron;
                bk.tag_output = kTagActNeuron;
                bk.tag_bias = kTagLayerWeights;
                bk.offset_input = cfg.neuron.k;
                bk.offset_output = cfg.neuron.k;
                bk.offset_bias = cfg.weights.k_b;
                bk.bias_role = PatchRole::Bias;
                bk.bias_slot_id = kSlotKBias;
                bk.emit_end_barrier = false;
                emit_bias_add_4core(cmd, bk);
            }
            if (need_v && cfg.has_v_bias) {
                BiasAddConfig bv;
                bv.M = cfg.M;
                bv.N = kv_dim;
                bv.tag_input = kTagActNeuron;
                bv.tag_output = kTagActNeuron;
                bv.tag_bias = kTagLayerWeights;
                bv.offset_input = cfg.neuron.v;
                bv.offset_output = cfg.neuron.v;
                bv.offset_bias = cfg.weights.v_b;
                bv.bias_role = PatchRole::Bias;
                bv.bias_slot_id = kSlotVBias;
                bv.emit_end_barrier = false;
                emit_bias_add_4core(cmd, bv);
            }
            cmd.emit_all_cores_barrier(next_msg());
        }

        // 2c. Optional full-width QK-Norm (applied across full q_dim/kv_dim before head split)
        if (cfg.has_full_qk_norm) {
            RmsNormConfig rnq;
            rnq.M = cfg.M;
            rnq.hidden = q_dim;
            rnq.eps = cfg.rms_eps;
            rnq.tag_input = kTagActNeuron;
            rnq.offset_input = cfg.neuron.q;
            rnq.tag_weight = kTagLayerWeights;
            rnq.offset_weight = cfg.weights.q_norm_w;
            rnq.tag_output = kTagActNeuron;
            rnq.offset_output = cfg.neuron.q;
            rnq.weight_role = PatchRole::Weight;
            rnq.patch_slot_id = kSlotQNormW;
            rnq.emit_end_barrier = !need_k;
            rnq.barrier_msg_id = need_k ? 0x18 : next_msg();
            emit_rmsnorm_4core(cmd, rnq);

            if (need_k) {
                RmsNormConfig rnk;
                rnk.M = cfg.M;
                rnk.hidden = kv_dim;
                rnk.eps = cfg.rms_eps;
                rnk.tag_input = kTagActNeuron;
                rnk.offset_input = cfg.neuron.k;
                rnk.tag_weight = kTagLayerWeights;
                rnk.offset_weight = cfg.weights.k_norm_w;
                rnk.tag_output = kTagActNeuron;
                rnk.offset_output = cfg.neuron.k;
                rnk.weight_role = PatchRole::Weight;
                rnk.patch_slot_id = kSlotKNormW;
                rnk.emit_end_barrier = true;
                rnk.barrier_msg_id = next_msg();
                emit_rmsnorm_4core(cmd, rnk);
            }
        }
    }
}

template<class Next>
static void emit_layer_fa(MultiCoreCmdBuffer& cmd, const TransformerLayerConfig& cfg, Next next_msg,
                          bool write_only = false) {
    GqaAttentionConfig attn;
    attn.M = cfg.M;
    attn.kv_bucket = cfg.kv_bucket;
    attn.max_seq = cfg.max_seq;
    attn.n_heads = cfg.n_heads;
    attn.n_kv_heads = cfg.n_kv_heads;
    attn.head_dim = cfg.head_dim;
    attn.rotary_dim = cfg.rotary_dim;
    attn.has_rope = cfg.has_rope;
    attn.rope_interleaved = cfg.rope_interleaved;
    attn.attn_scale = cfg.attn_scale;
    attn.has_qk_norm = cfg.has_qk_norm && !cfg.has_full_qk_norm;
    attn.qk_norm_post_rope = cfg.qk_norm_post_rope && !cfg.has_full_qk_norm;
    attn.has_v_norm = cfg.has_v_norm;
    attn.v_norm_eps = cfg.v_norm_eps;
    attn.skip_kv_write = cfg.fa_skip_kv_write;
    attn.kv_write_only = write_only;
    attn.attn_output_gate = cfg.attn_output_gate;
    attn.attn_output_gate_separate = cfg.attn_output_gate_separate;
    attn.attn_output_gate_per_head = cfg.attn_output_gate_per_head;
    attn.rms_eps = cfg.rms_eps;
    attn.n_streams = cfg.fa_n_streams;
    attn.per_token_kv_write = cfg.fa_per_token_kv_write;
    attn.causal_suffix = cfg.fa_causal_suffix;
    attn.diagonal_mask = cfg.rope_mask.diagonal_mask;
    attn.per_stream_kv_read = cfg.fa_per_stream_kv_read;
    attn.kv_read_stream_stride = cfg.fa_kv_read_stream_stride;
    for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
        attn.kv_read_tags[s] = cfg.fa_kv_read_tags[s];
        attn.kv_write_tags[s] = cfg.fa_kv_write_tags[s];
        attn.kv_write_sub256_offs[s] = cfg.fa_kv_write_sub256_offs[s];
    }
    attn.kv_write_runs = cfg.fa_kv_write_runs;

    attn.tag_q = kTagActNeuron;
    attn.tag_k = kTagActNeuron;
    attn.tag_v = kTagActNeuron;
    attn.tag_out = kTagActNeuron;
    attn.offset_q = cfg.neuron.q;
    attn.offset_attn_gate = cfg.neuron.attn_gate;
    if (cfg.fused_qkv) {
        const uint32_t q_dim = cfg.n_heads * cfg.head_dim;
        const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const uint32_t qkv_dim = q_dim + 2u * kv_dim;
        attn.offset_k = cfg.neuron.q + static_cast<uint64_t>(q_dim) * 2ULL;
        attn.offset_v = cfg.neuron.q + static_cast<uint64_t>(q_dim + kv_dim) * 2ULL;
        attn.q_row_stride_elems = qkv_dim;
        attn.kv_row_stride_elems = qkv_dim;
    } else {
        attn.offset_k = cfg.neuron.k;
        attn.offset_v = cfg.k_eq_v ? cfg.neuron.k : cfg.neuron.v;
    }
    attn.offset_out = cfg.neuron.attn_out;

    attn.tag_qk_norm_w = kTagLayerWeights;
    attn.offset_q_norm_w = cfg.weights.q_norm_w;
    attn.offset_k_norm_w = cfg.weights.k_norm_w;
    attn.slot_q_norm_w = kSlotQNormW;
    attn.slot_k_norm_w = kSlotKNormW;

    attn.has_attn_sinks = cfg.has_attn_sinks;
    attn.tag_attn_sinks = kTagLayerWeights;
    attn.offset_attn_sinks = cfg.weights.attn_sinks;
    attn.slot_attn_sinks = kSlotAttnSinks;

    attn.tag_kv_k_read = cfg.fa_tag_kv_k_read;
    attn.tag_kv_v_read = cfg.fa_tag_kv_v_read;
    attn.tag_kv_k_write = cfg.fa_tag_kv_k_write;
    attn.tag_kv_v_write = cfg.fa_tag_kv_v_write;
    attn.offset_kv_k_read = cfg.kv_k_layer_offset;
    attn.offset_kv_v_read = cfg.kv_v_layer_offset;
    attn.offset_kv_k_write = cfg.kv_k_layer_offset;
    attn.offset_kv_v_write = cfg.kv_v_layer_offset;
    attn.slot_kv_k_read = kSlotKvKRead;
    attn.slot_kv_v_read = kSlotKvVRead;
    attn.slot_kv_k_write = kSlotKvKWrite;
    attn.slot_kv_v_write = kSlotKvVWrite;

    attn.tag_rope_mask = kTagRopeMask;
    attn.offset_rope_cos = cfg.rope_mask.cos_off;
    attn.offset_rope_sin = cfg.rope_mask.sin_off;
    attn.offset_attn_mask = cfg.rope_mask.mask_off;
    attn.offset_kv_rows = cfg.rope_mask.kv_rows_off;

    attn.offset_splitk_scratch = cfg.neuron.fa_splitk;
    attn.emit_end_barrier = true;
    const bool use_splitk = attn.can_shard_splitk(cmd.num_cores());
    if (attn.can_shard_queries(cmd.num_cores()) || attn.can_shard_streams(cmd.num_cores()) || use_splitk)
        attn.kv_ready_msg_id = next_msg();
    if (use_splitk)
        attn.splitk_ready_msg_id = next_msg();
    attn.barrier_msg_id = next_msg();
    emit_gqa_attention_4core(cmd, attn);
}

template<class Next>
static void emit_layer_output(MultiCoreCmdBuffer& cmd, const TransformerLayerConfig& cfg, Next next_msg,
                              C2cProjection* exchange = nullptr) {
    if (!cfg.is_gdn && !cfg.is_shortconv) {
        const auto emit_linear = layer_projection(cmd, cfg, next_msg, exchange);
        const uint32_t q_dim = cfg.n_heads * cfg.head_dim;
        // 4. O-proj: attn_out [M, q_dim] -> proj_tmp [M, hidden]
        emit_linear(q_dim, cfg.hidden_size, cfg.quant.o_bits, cfg.quant.o_sym_zp,
                    cfg.neuron.attn_out, cfg.neuron.proj_tmp,
                    cfg.weights.o_w, cfg.weights.o_q, kSlotOProj, /*end_barrier=*/true);
        if (cfg.has_o_bias) {
            BiasAddConfig bo;
            bo.M = cfg.M;
            bo.N = cfg.hidden_size;
            bo.tag_input = kTagActNeuron;
            bo.tag_output = kTagActNeuron;
            bo.tag_bias = kTagLayerWeights;
            bo.offset_input = cfg.neuron.proj_tmp;
            bo.offset_output = cfg.neuron.proj_tmp;
            bo.offset_bias = cfg.weights.o_b;
            bo.bias_role = PatchRole::Bias;
            bo.bias_slot_id = kSlotOBias;
            bo.emit_end_barrier = true;
            bo.barrier_msg_id = next_msg();
            emit_bias_add_4core(cmd, bo);
        }
    }

    if (cfg.skip_post_attn_res_norm) {
        return;
    }

    // 4b. Optional post-attention RMSNorm (4-Norm sandwich): proj_tmp -> proj_tmp
    if (cfg.has_attn_post_norm) {
        RmsNormConfig rn;
        rn.M = cfg.M;
        rn.hidden = cfg.hidden_size;
        rn.eps = (cfg.attn_post_norm_eps > 0.0f) ? cfg.attn_post_norm_eps : cfg.rms_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = cfg.neuron.proj_tmp;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = cfg.weights.attn_post_norm_w;
        rn.tag_output = kTagActNeuron;
        rn.offset_output = cfg.neuron.proj_tmp;
        rn.weight_role = PatchRole::Weight;
        rn.patch_slot_id = kSlotAttnPostNormW;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = next_msg();
        emit_rmsnorm_4core(cmd, rn);
    }

    // 5 + 6. Residual Add 1 + Post-Attention RMSNorm (fused when enabled!)
    if (cfg.use_fused_res_norm) {
        ResidualRmsNormConfig rrn;
        rrn.M = cfg.M;
        rrn.hidden = cfg.hidden_size;
        rrn.eps = cfg.rms_eps;
        rrn.tag_a = kTagActNeuron;
        rrn.tag_b = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.tag_hidden_out = kTagActNeuron;
        rrn.tag_norm_out = kTagActNeuron;
        rrn.offset_a = cfg.neuron.hidden;
        rrn.offset_b = cfg.neuron.proj_tmp;
        rrn.offset_weight = cfg.weights.ffn_norm_w;
        rrn.offset_hidden_out = cfg.neuron.hidden;
        rrn.offset_norm_out = cfg.neuron.norm;
        rrn.weight_role = PatchRole::Weight;
        rrn.patch_slot_id = kSlotFfnNormW;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = next_msg();
        emit_residual_rmsnorm_4core(cmd, rrn);
    } else {
        {
            ResidualAddConfig add;
            add.M = cfg.M;
            add.hidden = cfg.hidden_size;
            add.tag_a = kTagActNeuron;
            add.tag_b = kTagActNeuron;
            add.tag_output = kTagActNeuron;
            add.offset_a = cfg.neuron.hidden;
            add.offset_b = cfg.neuron.proj_tmp;
            add.offset_output = cfg.neuron.hidden;
            add.emit_end_barrier = true;
            add.barrier_msg_id = next_msg();
            emit_residual_add_4core(cmd, add);
        }
        {
            RmsNormConfig rn;
            rn.M = cfg.M;
            rn.hidden = cfg.hidden_size;
            rn.eps = cfg.rms_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = cfg.neuron.hidden;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = cfg.weights.ffn_norm_w;
            rn.tag_output = kTagActNeuron;
            rn.offset_output = cfg.neuron.norm;
            rn.weight_role = PatchRole::Weight;
            rn.patch_slot_id = kSlotFfnNormW;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, rn);
        }
    }
}

void emit_transformer_attn_and_resnorm_4core(MultiCoreCmdBuffer& cmd,
                                             const TransformerLayerConfig& cfg,
                                             uint16_t& msg) {
    emit_transformer_attn_and_resnorm_4core(cmd, cfg, msg, nullptr);
}

void emit_transformer_attn_and_resnorm_4core(MultiCoreCmdBuffer& cmd,
                                             const TransformerLayerConfig& cfg,
                                             uint16_t& msg,
                                             C2cProjection* exchange) {
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    emit_layer_inputs(cmd, cfg, next_msg, exchange);
    if (!cfg.is_gdn && !cfg.is_shortconv) emit_layer_fa(cmd, cfg, next_msg);
    emit_layer_output(cmd, cfg, next_msg, exchange);
}

void emit_transformer_ffn_4core(MultiCoreCmdBuffer& cmd,
                                const TransformerLayerConfig& cfg,
                                uint16_t& msg) {
    emit_transformer_ffn_4core(cmd, cfg, msg, nullptr);
}

void emit_transformer_ffn_4core(MultiCoreCmdBuffer& cmd,
                                const TransformerLayerConfig& cfg,
                                uint16_t& msg,
                                C2cProjection* exchange) {
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    if (cfg.ffn_starts_with_res_norm) {
        if (!cfg.skip_start_barrier) {
            cmd.emit_all_cores_barrier(next_msg());
        }
        if (cfg.has_attn_post_norm) {
            RmsNormConfig rn;
            rn.M = cfg.M;
            rn.hidden = cfg.hidden_size;
            rn.eps = (cfg.attn_post_norm_eps > 0.0f) ? cfg.attn_post_norm_eps : cfg.rms_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = cfg.neuron.proj_tmp;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = cfg.weights.attn_post_norm_w;
            rn.tag_output = kTagActNeuron;
            rn.offset_output = cfg.neuron.proj_tmp;
            rn.weight_role = PatchRole::Weight;
            rn.patch_slot_id = kSlotAttnPostNormW;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, rn);
        }
        ResidualRmsNormConfig rrn;
        rrn.M = cfg.M;
        rrn.hidden = cfg.hidden_size;
        rrn.eps = cfg.rms_eps;
        rrn.tag_a = kTagActNeuron;
        rrn.tag_b = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.tag_hidden_out = kTagActNeuron;
        rrn.tag_norm_out = kTagActNeuron;
        rrn.offset_a = cfg.neuron.hidden;
        rrn.offset_b = cfg.neuron.proj_tmp;
        rrn.offset_weight = cfg.weights.ffn_norm_w;
        rrn.offset_hidden_out = cfg.neuron.hidden;
        rrn.offset_norm_out = cfg.neuron.norm;
        rrn.weight_role = PatchRole::Weight;
        rrn.patch_slot_id = kSlotFfnNormW;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = next_msg();
        emit_residual_rmsnorm_4core(cmd, rrn);
    }

    const auto emit_linear = layer_projection(cmd, cfg, next_msg, exchange);

    // 7 + 8. Gate & Up projections + SwiGLU (fused in-LMEM when enabled!)
    if (cfg.use_fused_swiglu && (cfg.ffn_size % 64u) == 0 &&
        cfg.quant.gate_bits != 16u && cfg.quant.up_bits != 16u) {
        Dq2FusedSwiGluConfig fsg;
        fsg.M = cfg.M;
        fsg.K = cfg.hidden_size;
        fsg.N = cfg.ffn_size;
        fsg.group_size = cfg.quant.group_size;
        fsg.gate_bits = cfg.quant.gate_bits;
        fsg.up_bits = cfg.quant.up_bits;
        fsg.act = cfg.ffn_glu_act;
        fsg.weight_signed = false;
        fsg.gate_sym_zp_bf16 = cfg.quant.gate_sym_zp;
        fsg.up_sym_zp_bf16 = cfg.quant.up_sym_zp;
        fsg.tag_input = kTagActNeuron;
        fsg.tag_output = kTagActNeuron;
        fsg.tag_weight = kTagLayerWeights;
        fsg.tag_scale_zp = kTagLayerWeights;
        fsg.offset_input = cfg.neuron.norm;
        fsg.offset_output = cfg.neuron.swiglu;
        fsg.offset_gate_w = cfg.weights.gate_w;
        fsg.offset_gate_q = cfg.weights.gate_q;
        fsg.offset_up_w = cfg.weights.up_w;
        fsg.offset_up_q = cfg.weights.up_q;
        fsg.slot_gate = kSlotGateProj;
        fsg.slot_up = kSlotUpProj;
        fsg.emit_barriers = false;
        emit_dq2_fused_swiglu_4core(cmd, fsg);
        cmd.emit_all_cores_barrier(next_msg());
    } else {
        emit_linear(cfg.hidden_size, cfg.ffn_size, cfg.quant.gate_bits, cfg.quant.gate_sym_zp,
                    cfg.neuron.norm, cfg.neuron.gate,
                    cfg.weights.gate_w, cfg.weights.gate_q, kSlotGateProj, /*end_barrier=*/false);
        emit_linear(cfg.hidden_size, cfg.ffn_size, cfg.quant.up_bits, cfg.quant.up_sym_zp,
                    cfg.neuron.norm, cfg.neuron.up,
                    cfg.weights.up_w, cfg.weights.up_q, kSlotUpProj, /*end_barrier=*/true);

        SwiGluConfig sg;
        sg.M = cfg.M;
        sg.ffn_size = cfg.ffn_size;
        sg.act = cfg.ffn_glu_act;
        sg.tag_gate = kTagActNeuron;
        sg.tag_up = kTagActNeuron;
        sg.tag_output = kTagActNeuron;
        sg.offset_gate = cfg.neuron.gate;
        sg.offset_up = cfg.neuron.up;
        sg.offset_output = cfg.neuron.swiglu;
        sg.emit_end_barrier = true;
        sg.barrier_msg_id = next_msg();
        emit_swiglu_4core(cmd, sg);
    }

    // 9. Down projection: swiglu -> proj_tmp [M, hidden]
    emit_linear(cfg.ffn_size, cfg.hidden_size, cfg.quant.down_bits, cfg.quant.down_sym_zp,
                cfg.neuron.swiglu, cfg.neuron.proj_tmp,
                cfg.weights.down_w, cfg.weights.down_q, kSlotDownProj, /*end_barrier=*/true);

    // 9b. Optional post-FFN RMSNorm (4-Norm sandwich): proj_tmp -> proj_tmp
    // In TP mode (defer_ffn_post_norm=true), skip here so AllReduce sums raw partials first.
    if (cfg.has_ffn_post_norm && !cfg.defer_ffn_post_norm) {
        RmsNormConfig rn;
        rn.M = cfg.M;
        rn.hidden = cfg.hidden_size;
        rn.eps = (cfg.ffn_post_norm_eps > 0.0f) ? cfg.ffn_post_norm_eps : cfg.rms_eps;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = cfg.neuron.proj_tmp;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = cfg.weights.ffn_post_norm_w;
        rn.tag_output = kTagActNeuron;
        rn.offset_output = cfg.neuron.proj_tmp;
        rn.weight_role = PatchRole::Weight;
        rn.patch_slot_id = kSlotFfnPostNormW;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = next_msg();
        emit_rmsnorm_4core(cmd, rn);
    }

    // 10. Residual Add 2: hidden = (hidden + proj_tmp) [* out_scale]
    // Can only be skipped when fused into next layer/head RMSNorm AND no gated PLE or out_scale follows!
    if (cfg.has_gated_ple || cfg.has_out_scale || !cfg.skip_end_residual) {
        ResidualAddConfig add;
        add.M = cfg.M;
        add.hidden = cfg.hidden_size;
        add.tag_a = kTagActNeuron;
        add.tag_b = kTagActNeuron;
        add.tag_output = kTagActNeuron;
        add.offset_a = cfg.neuron.hidden;
        add.offset_b = cfg.neuron.proj_tmp;
        add.offset_output = cfg.neuron.hidden;
        if (!cfg.has_gated_ple && cfg.has_out_scale) {
            add.has_out_scale = true;
            add.tag_out_scale = kTagLayerWeights;
            add.offset_out_scale = cfg.weights.out_scale;
            add.out_scale_role = PatchRole::Weight;
            add.out_scale_slot_id = kSlotLayerOutScale;
        }
        add.emit_end_barrier = true;
        add.barrier_msg_id = next_msg();
        emit_residual_add_4core(cmd, add);
    }

    // 11. Optional Gated Per-Layer Residual Input Projection (+ fused layer-end out_scale)
    if (cfg.has_gated_ple) {
        emit_linear(cfg.hidden_size, cfg.ple_dim, cfg.quant.ple_gate_bits, cfg.quant.ple_gate_sym_zp,
                    cfg.neuron.hidden, cfg.neuron.ple_gate,
                    cfg.weights.ple_gate_w, cfg.weights.ple_gate_q,
                    kSlotGatedPleGateProj, /*end_barrier=*/true, cfg.ple_gate_tag);
        {
            SwiGluConfig pglu;
            pglu.M = cfg.M;
            pglu.ffn_size = cfg.ple_dim;
            pglu.act = cfg.ple_glu_act;
            pglu.tag_gate = kTagActNeuron;
            pglu.tag_up = kTagActNeuron;
            pglu.tag_output = kTagActNeuron;
            pglu.offset_gate = cfg.neuron.ple_gate;
            pglu.offset_up = cfg.neuron.ple_inp + cfg.weights.ple_inp_off;
            pglu.offset_output = cfg.neuron.ple_gate;
            pglu.up_row_stride = cfg.ple_total_dim;
            pglu.up_role = PatchRole::Input;
            pglu.up_slot_id = kSlotGatedPleInp;
            pglu.emit_end_barrier = true;
            pglu.barrier_msg_id = next_msg();
            emit_swiglu_4core(cmd, pglu);
        }
        emit_linear(cfg.ple_dim, cfg.hidden_size, cfg.quant.ple_proj_bits, cfg.quant.ple_proj_sym_zp,
                    cfg.neuron.ple_gate, cfg.neuron.proj_tmp,
                    cfg.weights.ple_proj_w, cfg.weights.ple_proj_q,
                    kSlotGatedPleProj, /*end_barrier=*/true, cfg.ple_proj_tag);
        {
            RmsNormConfig rn;
            rn.M = cfg.M;
            rn.hidden = cfg.hidden_size;
            rn.eps = cfg.rms_eps;
            rn.tag_input = kTagActNeuron;
            rn.offset_input = cfg.neuron.proj_tmp;
            rn.tag_weight = kTagLayerWeights;
            rn.offset_weight = cfg.weights.ple_post_norm_w;
            rn.tag_output = kTagActNeuron;
            rn.offset_output = cfg.neuron.proj_tmp;
            rn.weight_role = PatchRole::Weight;
            rn.patch_slot_id = kSlotGatedPlePostNormW;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, rn);
        }
        {
            ResidualAddConfig add;
            add.M = cfg.M;
            add.hidden = cfg.hidden_size;
            add.tag_a = kTagActNeuron;
            add.tag_b = kTagActNeuron;
            add.tag_output = kTagActNeuron;
            add.offset_a = cfg.neuron.hidden;
            add.offset_b = cfg.neuron.proj_tmp;
            add.offset_output = cfg.neuron.hidden;
            if (cfg.has_out_scale) {
                add.has_out_scale = true;
                add.tag_out_scale = kTagLayerWeights;
                add.offset_out_scale = cfg.weights.out_scale;
                add.out_scale_role = PatchRole::Weight;
                add.out_scale_slot_id = kSlotLayerOutScale;
            }
            add.emit_end_barrier = true;
            add.barrier_msg_id = next_msg();
            emit_residual_add_4core(cmd, add);
        }
    }
}

MultiCoreCmdBuffer jit_transformer_layer_4core(const TransformerLayerConfig& cfg,
                                               uint32_t num_cores,
                                               uint32_t core_start) {
    return detail::jit_layer_part_4core(cfg, detail::LayerPart::Whole, num_cores, core_start);
}

MultiCoreCmdBuffer jit_transformer_kv_update_4core(const TransformerLayerConfig& cfg,
                                                   uint32_t num_cores, uint32_t core_start) {
    if (cfg.is_gdn || cfg.is_shortconv || cfg.fa_skip_kv_write)
        throw std::invalid_argument("KV updates require a writable attention cache");
    MultiCoreCmdBuffer cmd(num_cores, core_start);
    uint16_t msg = 0x18;
    auto next_msg = [&]() { return msg++; };
    emit_layer_inputs(cmd, cfg, next_msg);
    emit_layer_fa(cmd, cfg, next_msg, /*write_only=*/true);
    cmd.finalize();
    return cmd;
}

MultiCoreCmdBuffer detail::jit_layer_part_4core(const TransformerLayerConfig& cfg, LayerPart part,
                                                 uint32_t num_cores, uint32_t core_start) {
    if ((part == LayerPart::Recurrent && !cfg.is_gdn) ||
        (cfg.is_gdn && part != LayerPart::Whole && part != LayerPart::Recurrent && part != LayerPart::Ffn) ||
        (cfg.is_shortconv && part != LayerPart::Whole && part != LayerPart::Ffn))
        throw std::invalid_argument("only full attention has a separate KV-dependent program");
    MultiCoreCmdBuffer cmd(num_cores, core_start);
    uint16_t msg = 0x18;
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    switch (part) {
        case LayerPart::Whole:
            emit_transformer_attn_and_resnorm_4core(cmd, cfg, msg);
            break;
        case LayerPart::Qkv:
            emit_layer_inputs(cmd, cfg, next_msg);
            cmd.finalize();
            return cmd;
        case LayerPart::Attention:
            emit_layer_fa(cmd, cfg, next_msg);
            cmd.finalize();
            return cmd;
        case LayerPart::Recurrent:
            emit_transformer_attn_and_resnorm_4core(cmd, cfg, msg);
            cmd.finalize();
            return cmd;
        case LayerPart::OutputNorm:
            emit_layer_output(cmd, cfg, next_msg);
            cmd.finalize();
            return cmd;
        case LayerPart::Ffn:
            break;
        case LayerPart::Output:
            emit_layer_output(cmd, cfg, next_msg);
            break;
    }

    emit_transformer_ffn_4core(cmd, cfg, msg);

    cmd.finalize();
    return cmd;
}

detail::LayerBindings detail::LayerBindings::attention(
        const LayerWeightOffsets& w, uint64_t kv_k_layer_off, uint64_t kv_v_layer_off) {
    LayerBindings out;
    out.set(PatchRole::Weight, kTagLayerWeights, w.attn_norm_w, kSlotAttnNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.q_w, kSlotQProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.q_q, kSlotQProj);
    out.set(PatchRole::Bias, kTagLayerWeights, w.q_b, kSlotQBias);
    out.set(PatchRole::Weight, kTagLayerWeights, w.attn_gate_w, kSlotAttnGateProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.attn_gate_q, kSlotAttnGateProj);
    out.set(PatchRole::Bias, kTagLayerWeights, w.attn_gate_b, kSlotAttnGateBias);
    out.set(PatchRole::Weight, kTagLayerWeights, w.k_w, kSlotKProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.k_q, kSlotKProj);
    out.set(PatchRole::Bias, kTagLayerWeights, w.k_b, kSlotKBias);
    out.set(PatchRole::Weight, kTagLayerWeights, w.v_w, kSlotVProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.v_q, kSlotVProj);
    out.set(PatchRole::Bias, kTagLayerWeights, w.v_b, kSlotVBias);
    out.set(PatchRole::Weight, kTagLayerWeights, w.q_norm_w, kSlotQNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.k_norm_w, kSlotKNormW);
    out.set(PatchRole::KvCacheK, kKeepExistingTag, kv_k_layer_off, kSlotKvKRead);
    out.set(PatchRole::KvCacheV, kKeepExistingTag, kv_v_layer_off, kSlotKvVRead);
    out.set(PatchRole::KvCacheK, kKeepExistingTag, kv_k_layer_off, kSlotKvKWrite);
    out.set(PatchRole::KvCacheV, kKeepExistingTag, kv_v_layer_off, kSlotKvVWrite);
    out.set(PatchRole::Weight, kTagLayerWeights, w.o_w, kSlotOProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.o_q, kSlotOProj);
    out.set(PatchRole::Bias, kTagLayerWeights, w.o_b, kSlotOBias);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ffn_norm_w, kSlotFfnNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.gate_w, kSlotGateProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.gate_q, kSlotGateProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.up_w, kSlotUpProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.up_q, kSlotUpProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.down_w, kSlotDownProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.down_q, kSlotDownProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.attn_post_norm_w, kSlotAttnPostNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ffn_post_norm_w, kSlotFfnPostNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.out_scale, kSlotLayerOutScale);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ple_gate_w, kSlotGatedPleGateProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.ple_gate_q, kSlotGatedPleGateProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ple_proj_w, kSlotGatedPleProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.ple_proj_q, kSlotGatedPleProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ple_post_norm_w, kSlotGatedPlePostNormW);
    out.set(PatchRole::Input, kTagActNeuron, w.ple_inp_off, kSlotGatedPleInp);
    return out;
}

size_t patch_layer_cmd_buffer(MultiCoreCmdBuffer& cmd_buf,
                              const LayerWeightOffsets& w,
                              uint64_t kv_k_layer_off,
                              uint64_t kv_v_layer_off) {
    return detail::LayerBindings::attention(w, kv_k_layer_off, kv_v_layer_off).apply(cmd_buf);
}

detail::LayerBindings detail::LayerBindings::recurrent(
        const LayerWeightOffsets& w, uint64_t conv_state_layer_off, uint64_t rec_state_layer_off) {
    LayerBindings out;
    out.set(PatchRole::Weight, kTagLayerWeights, w.attn_norm_w, kSlotAttnNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.qkv_w, kSlotGdnQkvProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.qkv_q, kSlotGdnQkvProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.z_w, kSlotGdnZProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.z_q, kSlotGdnZProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.alpha_w, kSlotGdnAlphaProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.alpha_q, kSlotGdnAlphaProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.beta_w, kSlotGdnBetaProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.beta_q, kSlotGdnBetaProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.conv_w, kSlotGdnConvW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.neg_a, kSlotGdnNegA);
    out.set(PatchRole::Weight, kTagLayerWeights, w.dt_bias, kSlotGdnDtBias);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ssm_norm_w, kSlotGdnSsmNorm);
    out.set(PatchRole::Custom, kTagGdnConvState, conv_state_layer_off, kSlotGdnConvState);
    out.set(PatchRole::Custom, kTagGdnRecState, rec_state_layer_off, kSlotGdnRecState);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ssm_out_w, kSlotGdnOutProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.ssm_out_q, kSlotGdnOutProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ffn_norm_w, kSlotFfnNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.gate_w, kSlotGateProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.gate_q, kSlotGateProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.up_w, kSlotUpProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.up_q, kSlotUpProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.down_w, kSlotDownProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.down_q, kSlotDownProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.attn_post_norm_w, kSlotAttnPostNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ffn_post_norm_w, kSlotFfnPostNormW);
    out.set(PatchRole::Weight, kTagLayerWeights, w.out_scale, kSlotLayerOutScale);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ple_gate_w, kSlotGatedPleGateProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.ple_gate_q, kSlotGatedPleGateProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ple_proj_w, kSlotGatedPleProj);
    out.set(PatchRole::ScaleZp, kTagLayerWeights, w.ple_proj_q, kSlotGatedPleProj);
    out.set(PatchRole::Weight, kTagLayerWeights, w.ple_post_norm_w, kSlotGatedPlePostNormW);
    out.set(PatchRole::Input, kTagActNeuron, w.ple_inp_off, kSlotGatedPleInp);
    return out;
}

size_t patch_gdn_layer_cmd_buffer(MultiCoreCmdBuffer& cmd_buf,
                                  const LayerWeightOffsets& w,
                                  uint64_t conv_state_layer_off,
                                  uint64_t rec_state_layer_off) {
    return detail::LayerBindings::recurrent(w, conv_state_layer_off, rec_state_layer_off).apply(cmd_buf);
}

void emit_output_head_4core(MultiCoreCmdBuffer& cmd, const OutputHeadConfig& cfg, uint16_t& msg) {
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };
    if (!cfg.skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_msg());
    }

    // 1. Final output_norm (or fused last-layer ResidualAdd 2 + output_norm!): [M, hidden] -> norm_tmp
    const bool fold_logit_scale_in_norm =
        (cfg.logit_softcap <= 0.0f && std::fabs(cfg.logit_scale - 1.0f) > 1e-6f);
    if (fold_logit_scale_in_norm && (cfg.fuse_input_res_norm || cfg.has_output_bias)) {
        throw std::invalid_argument("OutputHeadConfig: logit_scale without softcap incompatible with fused res_norm or output_bias");
    }
    if (cfg.fuse_input_res_norm) {
        if (cfg.has_prev_ffn_post_norm) {
            RmsNormConfig rn;
            rn.M = cfg.M;
            rn.hidden = cfg.hidden_size;
            rn.eps = (cfg.prev_ffn_post_norm_eps > 0.0f) ? cfg.prev_ffn_post_norm_eps : cfg.rms_eps;
            rn.tag_input = cfg.tag_input;
            rn.offset_input = cfg.offset_res_b;
            rn.tag_weight = cfg.tag_head_weights;
            rn.offset_weight = cfg.offset_prev_ffn_post_norm_w;
            rn.tag_output = cfg.tag_input;
            rn.offset_output = cfg.offset_res_b;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = next_msg();
            emit_rmsnorm_4core(cmd, rn);
        }
        ResidualRmsNormConfig rrn;
        rrn.M = cfg.M;
        rrn.hidden = cfg.hidden_size;
        rrn.eps = cfg.rms_eps;
        rrn.tag_a = cfg.tag_input;
        rrn.tag_b = cfg.tag_input;
        rrn.tag_weight = cfg.tag_head_weights;
        rrn.tag_hidden_out = cfg.tag_input;
        rrn.tag_norm_out = cfg.tag_norm_tmp;
        rrn.offset_a = cfg.offset_input;
        rrn.offset_b = cfg.offset_res_b;
        rrn.offset_weight = cfg.offset_output_norm_w;
        rrn.offset_hidden_out = cfg.offset_input;
        rrn.offset_norm_out = cfg.offset_norm_tmp;
        rrn.weight_role = PatchRole::None;
        rrn.emit_end_barrier = true;
        rrn.barrier_msg_id = next_msg();
        emit_residual_rmsnorm_4core(cmd, rrn);
    } else {
        RmsNormConfig rn;
        rn.M = cfg.M;
        rn.hidden = cfg.hidden_size;
        rn.eps = cfg.rms_eps;
        if (fold_logit_scale_in_norm) {
            rn.weight_scale = cfg.logit_scale;
        }
        rn.tag_input = cfg.tag_input;
        rn.offset_input = cfg.offset_input;
        rn.tag_weight = cfg.tag_head_weights;
        rn.offset_weight = cfg.offset_output_norm_w;
        rn.tag_output = cfg.tag_norm_tmp;
        rn.offset_output = cfg.offset_norm_tmp;
        rn.input_role = PatchRole::Input;
        rn.weight_role = PatchRole::None;
        rn.output_role = PatchRole::None;
        rn.patch_slot_id = 100;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = next_msg();
        emit_rmsnorm_4core(cmd, rn);
    }

    // 2. 1/2/4-core lm_head: [M, hidden] @ [vocab_size, hidden]^T -> logits [M, vocab_size] BF16
    if (cfg.lm_head_bits == 16u) {
        Bf16MatMulConfig mm;
        mm.M = cfg.M;
        mm.K = cfg.hidden_size;
        mm.N = cfg.vocab_size;
        mm.tag_input = cfg.tag_norm_tmp;
        mm.offset_input = cfg.offset_norm_tmp;
        mm.tag_output = cfg.tag_logits;
        mm.offset_output = cfg.offset_logits;
        mm.tag_weight = cfg.tag_lm_head_w ? cfg.tag_lm_head_w : cfg.tag_head_weights;
        mm.offset_weight = cfg.offset_lm_head_w;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
    } else {
        Dq2MatMulConfig mm;
        mm.M = cfg.M;
        mm.K = cfg.hidden_size;
        mm.N = cfg.vocab_size;
        mm.group_size = cfg.group_size;
        mm.weight_bits = cfg.lm_head_bits;
        mm.weight_signed = false;
        mm.sym_zp_bf16 = cfg.lm_head_sym_zp;
        mm.tag_input = cfg.tag_norm_tmp;
        mm.offset_input = cfg.offset_norm_tmp;
        mm.tag_output = cfg.tag_logits;
        mm.offset_output = cfg.offset_logits;
        mm.tag_weight = cfg.tag_lm_head_w ? cfg.tag_lm_head_w : cfg.tag_head_weights;
        mm.offset_weight = cfg.offset_lm_head_w;
        mm.tag_scale_zp = cfg.tag_head_weights;
        mm.offset_scale_zp = cfg.offset_lm_head_q;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    }

    if (cfg.has_output_bias) {
        cmd.emit_all_cores_barrier(next_msg());
        BiasAddConfig bo;
        bo.M = cfg.M;
        bo.N = cfg.vocab_size;
        bo.tag_input = cfg.tag_logits;
        bo.tag_output = cfg.tag_logits;
        bo.tag_bias = cfg.tag_head_weights;
        bo.offset_input = cfg.offset_logits;
        bo.offset_output = cfg.offset_logits;
        bo.offset_bias = cfg.offset_output_b;
        bo.bias_role = PatchRole::None;
        bo.emit_end_barrier = true;
        bo.barrier_msg_id = next_msg();
        emit_bias_add_4core(cmd, bo);
    } else {
        cmd.emit_all_cores_barrier(next_msg());
    }

    if (cfg.logit_softcap > 0.0f) {
        LogitSoftcapConfig sc;
        sc.M = cfg.M;
        sc.N = cfg.vocab_size;
        sc.cap = cfg.logit_softcap;
        sc.pre_scale = cfg.logit_scale;
        sc.tag_input = cfg.tag_logits;
        sc.tag_output = cfg.tag_logits;
        sc.offset_input = cfg.offset_logits;
        sc.offset_output = cfg.offset_logits;
        sc.emit_end_barrier = true;
        sc.barrier_msg_id = next_msg();
        emit_logit_softcap_4core(cmd, sc);
    }
}

void emit_gated_ple_prologue_4core(MultiCoreCmdBuffer& cmd, const GatedPlePrologueConfig& cfg, uint16_t& msg) {
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };
    if (!cfg.skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_msg());
    }
    const uint32_t total_ple_dim = cfg.n_layers * cfg.ple_dim;
    if (cfg.proj_bits == 16u) {
        Bf16MatMulConfig mm;
        mm.M = cfg.M;
        mm.K = cfg.hidden_size;
        mm.N = total_ple_dim;
        mm.tag_input = cfg.tag_act;
        mm.offset_input = cfg.offset_hidden;
        mm.tag_output = cfg.tag_act;
        mm.offset_output = cfg.offset_ple_inp;
        mm.tag_weight = cfg.tag_proj_w;
        mm.offset_weight = cfg.offset_proj_w;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
    } else {
        Dq2MatMulConfig mm;
        mm.M = cfg.M;
        mm.K = cfg.hidden_size;
        mm.N = total_ple_dim;
        mm.group_size = cfg.group_size;
        mm.weight_bits = cfg.proj_bits;
        mm.weight_signed = false;
        mm.sym_zp_bf16 = cfg.proj_sym_zp;
        mm.tag_input = cfg.tag_act;
        mm.offset_input = cfg.offset_hidden;
        mm.tag_output = cfg.tag_act;
        mm.offset_output = cfg.offset_ple_inp;
        mm.tag_weight = cfg.tag_proj_w;
        mm.offset_weight = cfg.offset_proj_w;
        mm.tag_scale_zp = cfg.tag_proj_q;
        mm.offset_scale_zp = cfg.offset_proj_q;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    }
    cmd.emit_all_cores_barrier(next_msg());

    {
        RmsNormConfig rn;
        rn.M = cfg.M * cfg.n_layers;
        rn.hidden = cfg.ple_dim;
        rn.eps = cfg.proj_eps;
        rn.weight_scale = cfg.proj_norm_scale;
        rn.tag_input = cfg.tag_act;
        rn.offset_input = cfg.offset_ple_inp;
        rn.tag_weight = cfg.tag_norm_w;
        rn.offset_weight = cfg.offset_norm_w;
        rn.tag_output = cfg.tag_act;
        rn.offset_output = cfg.offset_ple_inp;
        rn.weight_role = PatchRole::None;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = next_msg();
        emit_rmsnorm_4core(cmd, rn);
    }

    {
        ResidualAddConfig add;
        add.M = cfg.M * cfg.n_layers;
        add.hidden = cfg.ple_dim;
        add.tag_a = cfg.tag_act;
        add.tag_b = cfg.tag_act;
        add.tag_output = cfg.tag_act;
        add.offset_a = cfg.offset_ple_inp;
        add.offset_b = cfg.offset_ple_tok_embd;
        add.offset_output = cfg.offset_ple_inp;
        add.emit_end_barrier = true;
        add.barrier_msg_id = next_msg();
        emit_residual_add_4core(cmd, add);
    }
}

MultiCoreCmdBuffer jit_output_head_4core(const OutputHeadConfig& cfg,
                                         uint32_t num_cores,
                                         uint32_t core_start) {
    MultiCoreCmdBuffer cmd(num_cores, core_start);
    uint16_t msg = 0x18;
    emit_output_head_4core(cmd, cfg, msg);
    cmd.finalize();
    return cmd;
}

void fill_rope_and_mask_buffer(std::vector<uint8_t>& out_buf,
                               const RopeMaskLayout& layout,
                               uint32_t start_pos, uint32_t M,
                               uint32_t head_dim, uint32_t kv_bucket,
                               float rope_theta) {
    out_buf.assign(static_cast<size_t>(layout.total_bytes), 0);
    const uint32_t half_D = head_dim / 2u;

    auto* cos_ptr = reinterpret_cast<float*>(out_buf.data() + layout.cos_off);
    auto* sin_ptr = reinterpret_cast<float*>(out_buf.data() + layout.sin_off);
    auto* mask_ptr = reinterpret_cast<float*>(out_buf.data() + layout.mask_off);

    std::vector<double> inv_freq(half_D);
    for (uint32_t i = 0; i < half_D; ++i) {
        double exponent = static_cast<double>(2u * i) / static_cast<double>(head_dim);
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(rope_theta), exponent);
    }

    for (uint32_t m = 0; m < M; ++m) {
        double pos = static_cast<double>(start_pos + m);
        for (uint32_t i = 0; i < half_D; ++i) {
            double ang = pos * inv_freq[i];
            cos_ptr[m * half_D + i] = static_cast<float>(std::cos(ang));
            sin_ptr[m * half_D + i] = static_cast<float>(std::sin(ang));
        }
        uint32_t cur_pos = start_pos + m;
        for (uint32_t k = 0; k < kv_bucket; ++k) {
            mask_ptr[m * kv_bucket + k] = (k <= cur_pos) ? 0.0f : -1e9f;
        }
    }
}

void fill_mrope_and_mask_buffer(std::vector<uint8_t>& out_buf,
                                const RopeMaskLayout& layout,
                                const int32_t* pos3, uint32_t kv_start_pos, uint32_t M,
                                uint32_t rotary_dim, uint32_t kv_bucket,
                                float rope_theta,
                                const uint32_t mrope_section[3],
                                bool mrope_interleaved) {
    if (!pos3) {
        fill_rope_and_mask_buffer(out_buf, layout, kv_start_pos, M, rotary_dim, kv_bucket, rope_theta);
        return;
    }
    out_buf.assign(static_cast<size_t>(layout.total_bytes), 0);
    const uint32_t half_R = rotary_dim / 2u;

    auto* cos_ptr = reinterpret_cast<float*>(out_buf.data() + layout.cos_off);
    auto* sin_ptr = reinterpret_cast<float*>(out_buf.data() + layout.sin_off);
    auto* mask_ptr = reinterpret_cast<float*>(out_buf.data() + layout.mask_off);

    std::vector<double> inv_freq(half_R);
    for (uint32_t i = 0; i < half_R; ++i) {
        double exponent = static_cast<double>(2u * i) / static_cast<double>(rotary_dim);
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(rope_theta), exponent);
    }

    // Build axis mapping for each frequency bin i in [0, half_R)
    std::vector<uint32_t> axis_of_bin(half_R, 0u);
    if (mrope_interleaved) {
        // Qwen3.5 interleaved M-RoPE:
        //   dim 1 (H) -> indices 1, 4, 7, ..., 1 + 3*(section[1]-1)
        //   dim 2 (W) -> indices 2, 5, 8, ..., 2 + 3*(section[2]-1)
        //   dim 0 (T) -> all remaining indices
        for (uint32_t dim = 1u; dim <= 2u; ++dim) {
            uint32_t limit = std::min(half_R, mrope_section[dim] * 3u);
            for (uint32_t idx = dim; idx < limit; idx += 3u) {
                axis_of_bin[idx] = dim;
            }
        }
    } else {
        // Contiguous M-RoPE sections: [0..s0) -> T, [s0..s0+s1) -> H, [s0+s1..half_R) -> W
        uint32_t s0 = mrope_section[0];
        uint32_t s1 = mrope_section[1];
        for (uint32_t i = 0; i < half_R; ++i) {
            if (i < s0) axis_of_bin[i] = 0u;
            else if (i < s0 + s1) axis_of_bin[i] = 1u;
            else axis_of_bin[i] = 2u;
        }
    }

    for (uint32_t m = 0; m < M; ++m) {
        const double p[3] = {
            static_cast<double>(pos3[m]),
            static_cast<double>(pos3[M + m]),
            static_cast<double>(pos3[2u * M + m]),
        };
        for (uint32_t i = 0; i < half_R; ++i) {
            double ang = p[axis_of_bin[i]] * inv_freq[i];
            cos_ptr[m * half_R + i] = static_cast<float>(std::cos(ang));
            sin_ptr[m * half_R + i] = static_cast<float>(std::sin(ang));
        }
        uint32_t cur_kv = kv_start_pos + m;
        for (uint32_t k = 0; k < kv_bucket; ++k) {
            mask_ptr[m * kv_bucket + k] = (k <= cur_kv) ? 0.0f : -1e9f;
        }
    }
}

} // namespace cv84x6
