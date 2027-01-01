#pragma once

#include "audio_npu_ops.hpp"
#include "conformer.hpp"
#include "whisper_state.hpp"

#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

struct ConformerEncPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    std::vector<detail::StaticProgram> progs;
    WhisperPackedSlab wslab;
    IonBuffer conv_w_ion;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_stem_in = 0;
    uint64_t off_enc_out = 0;
    uint64_t off_tail_mask = 0;
    uint64_t off_rope_cos = 0;
    uint64_t off_rope_sin = 0;
    uint32_t raw_frames = 0;
    uint32_t n_mel = 0;
    uint32_t S = 0;
    uint32_t H = 0;
    uint32_t out_dim = 0;
    uint32_t out_dim_pad = 0;
    uint32_t head_dim = 0;
    bool has_rope = false;
    RopeOpSpec rope_spec;
    RopeFreqTable rope_table;
};

struct ConformerCrossKvPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    detail::StaticProgram prog;
    IonBuffer act_ion;
    uint64_t off_enc_in = 0;
    uint32_t n_enc = 0;
    uint32_t S_pad = 0;
    uint32_t H = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint64_t layer_bytes = 0;
};

struct ConformerCrossKvCache {
    IonBuffer k_ion;
    IonBuffer v_ion;
    uint64_t structural_hash = 0;
    uint64_t enc_hash_lo = 0;
    uint64_t enc_hash_hi = 0;
    uint32_t n_layers = 0;
    uint32_t n_enc = 0;
    uint32_t S_pad = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    uint64_t layer_bytes = 0;
    bool valid = false;
};

struct ConformerSelfKvCache {
    const ggml_tensor* kv_k_tensor = nullptr;
    const ggml_tensor* kv_v_tensor = nullptr;
    IonBuffer k_ion;
    IonBuffer v_ion;
    uint32_t n_layers = 0;
    uint32_t max_seq = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint64_t layer_bytes = 0;
    bool valid = false;
};

struct ConformerDecProgEntry {
    detail::StaticProgram prog;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_hidden_in = 0;
    uint64_t off_result_norm = 0;
    uint64_t off_rope_cos = 0;
    uint64_t off_rope_sin = 0;
    uint64_t off_self_mask = 0;
    uint64_t off_cross_mask = 0;
    uint32_t M = 0;
    uint32_t M_head = 0;
    uint32_t kv_bucket = 0;
    uint32_t S_cross_pad = 0;
    uint32_t vocab_pad = 0;
    bool tail_single_row = false;
};

struct ConformerStftPlan {
    detail::StaticProgram prog;
    IonBuffer act_ion;
    IonBuffer w_ion;
    uint64_t off_in = 0;
    uint64_t off_out = 0;
    uint64_t off_w_re = 0;
    uint64_t off_w_im = 0;
    uint64_t off_w_mel = 0;
    uint32_t n_frames = 0;
    uint32_t frame_size = 0;
    uint32_t frame_size_pad = 0;
    uint32_t n_fft_bins = 0;
    uint32_t n_fft_pad = 0;
    uint32_t n_mel = 0;
    uint32_t n_mel_pad = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
};

struct StreamConfEncPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    std::vector<detail::StaticProgram> progs;
    WhisperPackedSlab wslab;
    IonBuffer conv_w_ion;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_stem_in[2] = {0, 0};
    uint64_t off_stem1_last = 0;
    uint64_t off_pos_emb = 0;
    uint64_t off_kq_mask = 0;
    uint64_t off_enc_out = 0;
    std::vector<uint64_t> off_state_in_k;
    std::vector<uint64_t> off_state_in_v;
    std::vector<uint64_t> off_state_out_k;
    std::vector<uint64_t> off_state_out_v;
    std::vector<uint64_t> off_state_in_conv;
    std::vector<uint64_t> off_state_out_conv;
    uint32_t raw_frames = 0;
    uint32_t n_mel = 0;
    uint32_t S = 0;
    uint32_t H = 0;
    uint32_t out_dim = 0;
    uint32_t out_dim_pad = 0;
    uint32_t C = 0;
    uint32_t P = 0;
    uint32_t stem1_w = 0;
    uint32_t stem1_ch = 0;
};

struct SharedInputLinearBatchPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    detail::StaticProgram prog;
    WhisperPackedSlab wslab;
    IonBuffer act_ion;
    uint64_t off_in = 0;
    std::vector<uint64_t> off_outs;
    uint32_t M = 0;
    uint32_t K = 0;
    uint32_t K_pad = 0;
    std::vector<uint32_t> Ns;
    std::vector<uint32_t> N_pads;
};

struct RelPosConformerEncPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    std::vector<detail::StaticProgram> progs;
    WhisperPackedSlab wslab;
    IonBuffer conv_w_ion;
    IonBuffer act_ion;
    IonBuffer p_rel_ion;
    IonBuffer dyn_ion;
    uint64_t off_stem_in = 0;
    uint64_t off_enc_out = 0;
    std::vector<uint64_t> off_stage_masks;
    uint64_t off_keep_mask = 0;
    uint64_t off_key_mask = 0;
    std::vector<uint64_t> off_p_rels;
    uint32_t in_frames = 0;
    uint32_t in_feat = 0;
    uint32_t S = 0;
    uint32_t S_pad = 0;
    uint32_t H = 0;
    uint32_t n_layers = 0;
    bool has_keep_mask = false;
    bool has_key_mask = false;
};

struct AudioCausalKvShadow {
    const void* ggml_k0_data = nullptr;
    const void* ggml_v0_data = nullptr;
    uint32_t n_layers = 0;
    uint32_t batch = 1;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t max_seq = 0;
    uint64_t half_kv_bytes = 0;   // bytes for K (or V) of 1 stream in 1 layer
    uint64_t stream_stride = 0;   // 2 * half_kv_bytes (K+V for 1 stream in 1 layer)
    uint64_t layer_stride = 0;    // batch * stream_stride
    int32_t last_slot = -1;       // valid for batch == 1 fast-path coherence
    IonBuffer kv_ion;
    bool valid = false;
};

struct AudioCausalDecProg {
    detail::StaticProgram prog;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_in = 0;
    uint64_t off_hidden_out = 0;
    uint64_t off_logits_out = 0;
    uint64_t off_rope_cos = 0;
    uint64_t off_rope_sin = 0;
    uint64_t off_attn_mask = 0;
    uint32_t M = 0;
    uint32_t kv_bucket = 0;
    uint32_t vocab_pad = 0;
};

struct AudioCausalModelSlab {
    WhisperPackedSlab wslab;
    IonBuffer params_ion;
    uint64_t off_inp_proj_b = 0;
    struct LayerOffs {
        uint64_t attn_nw = 0, attn_nb = 0;
        uint64_t qkv_b = 0, q_b = 0, k_b = 0, v_b = 0, o_b = 0;
        uint64_t q_nw = 0, k_nw = 0;
        uint64_t ffn_nw = 0, ffn_nb = 0;
        uint64_t gate_b = 0, up_b = 0, down_b = 0;
    };
    std::vector<LayerOffs> layer_offs;
    uint64_t off_final_nw = 0, off_final_nb = 0;
    uint64_t off_final2_nw = 0, off_final2_nb = 0;
    uint64_t off_lm_head_b = 0;
    RopeFreqTable rope_table;
    bool has_rope_table = false;
};

struct AudioDitCfmPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    std::vector<detail::StaticProgram> progs;
    WhisperPackedSlab wslab;
    IonBuffer params_ion;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_in_merge = 0;      // [B*T, merge_in_dim] BF16
    uint64_t off_x_btc = 0;         // [B*T, mel_dim] BF16 (for skip_linear concat)
    uint64_t off_out_mel = 0;       // [B*T, mel_pad] BF16
    uint64_t off_rope_cos = 0;
    uint64_t off_rope_sin = 0;
    uint64_t off_tail_mask = 0;
    // Per-batch AdaRMSNorm scale/bias & WaveNet g & final mod offsets in dyn_ion
    std::vector<uint64_t> off_dit_attn_s;
    std::vector<uint64_t> off_dit_attn_b;
    std::vector<uint64_t> off_dit_ffn_s;
    std::vector<uint64_t> off_dit_ffn_b;
    uint64_t off_dit_out_s = 0;
    uint64_t off_dit_out_b = 0;
    std::vector<uint64_t> off_wn_g;
    uint64_t off_final_s = 0;
    uint64_t off_final_b = 0;
    // Cached host weights for tiny timestep MLPs (2x256->512->512 + 27 mod linears + wavenet_cond)
    std::vector<float> t1_freqs, t1_w0, t1_b0, t1_w2, t1_b2;
    std::vector<float> t2_freqs, t2_w0, t2_b0, t2_w2, t2_b2;
    struct ModLin { std::vector<float> w, b; uint32_t in_d = 0, out_d = 0; };
    std::vector<ModLin> dit_attn_mod;
    std::vector<ModLin> dit_ffn_mod;
    ModLin dit_out_mod;
    ModLin wn_cond_mod;
    ModLin final_mod;
    uint32_t B = 0, T = 0, H = 0, mel_dim = 0, mel_pad = 0, merge_in_dim = 0, head_dim = 0;
    RopeFreqTable rope_table;
};

struct AudioHybridStateShadow {
    const void* ggml_gdn0_data = nullptr;
    const void* ggml_k0_data = nullptr;
    uint32_t n_gdn = 0;
    uint32_t n_attn = 0;
    uint32_t conv_dim = 0;
    uint32_t gdn_heads = 0;
    uint32_t gdn_head_dim = 0;
    uint32_t n_kv_heads = 0;
    uint32_t attn_head_dim = 0;
    uint32_t max_seq = 0;
    uint64_t gdn_conv_stride = 0;
    uint64_t gdn_rec_stride = 0;
    uint64_t kv_half_bytes = 0;
    uint64_t kv_layer_stride = 0;
    IonBuffer gdn_conv_ion;
    IonBuffer gdn_rec_ion;
    IonBuffer kv_ion;
    int32_t last_pos = -1;
    bool valid = false;
};

struct AudioHybridModelSlab {
    WhisperPackedSlab wslab;
    IonBuffer params_ion;
    uint64_t off_iota_u32 = 0;
    uint64_t off_out_norm_w = 0;
    struct LayerOffs {
        uint64_t attn_nw = 0;
        uint64_t ffn_nw = 0;
        uint64_t gdn_conv_w = 0;
        uint64_t gdn_neg_a = 0;
        uint64_t gdn_dt = 0;
        uint64_t gdn_norm = 0;
        uint64_t attn_temp = 0;
        uint64_t router_nw = 0;
        uint64_t router_bias = 0;
    };
    std::vector<LayerOffs> layer_offs;
    RopeFreqTable rope_table;
    bool has_rope_table = false;
};

struct AudioHybridProg {
    detail::StaticProgram prog;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_in_raw = 0;
    uint64_t off_logits_out = 0;
    uint64_t off_rope_cos = 0;
    uint64_t off_rope_sin = 0;
    uint64_t off_attn_mask = 0;
    uint32_t kv_bucket = 0;
    uint32_t out_pad = 0;
};

struct AudioUnrolledLstmPlan {
    std::vector<detail::StaticProgram> progs;
    IonBuffer w_ion;
    IonBuffer params_ion;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_in = 0;
    uint64_t off_h0 = 0;
    uint64_t off_c0 = 0;
    uint64_t off_seq_out = 0;
    uint64_t off_h_out = 0;
    uint64_t off_c_out = 0;
    uint64_t off_mask = 0;
    // Extra fields for stacked BiLSTM + AdaLN duration predictor
    uint64_t off_style = 0;
    uint64_t off_dur_feat_out = 0;
    uint64_t off_dur_logits_out = 0;
    struct AdaMod { std::vector<float> w, b; uint32_t in_d = 0, out_d = 0; uint64_t off_g = 0, off_b = 0; };
    std::vector<AdaMod> ada_mods;
    uint32_t T = 0, H_in = 0, H = 0, style_dim = 0, dur_out_dim = 0, dur_out_pad = 0;
};

struct AudioVocoderGenPlan {
    std::vector<detail::StaticProgram> progs;
    IonBuffer w_ion;
    IonBuffer params_ion;
    IonBuffer act_ion;
    IonBuffer scratch_ion;
    IonBuffer dyn_ion;
    uint64_t off_dec_in = 0;
    uint64_t off_cond_in = 0;
    uint64_t off_out = 0;
    struct AdaInHostLin {
        std::vector<float> w, b;
        uint32_t in_d = 0, C = 0;
        uint64_t off_gamma = 0;
        uint64_t off_beta = 0;
    };
    std::vector<AdaInHostLin> adains;
    uint32_t T_dec = 0, C_dec = 0, T_cond = 0, C_cond = 0, T_out = 0, C_out = 0, style_dim = 0;
};

struct AudioLfmTensorKey {
    ggml_backend_buffer_t buffer = nullptr;
    uint64_t buffer_id = 0;
    uint64_t write_epoch = 0;
    uint64_t clear_epoch = 0;
    uintptr_t data_addr = 0;
    int32_t type = 0;
    int64_t ne[4] = {0, 0, 0, 0};
    size_t nb[4] = {0, 0, 0, 0};

    bool operator==(const AudioLfmTensorKey& o) const noexcept {
        return buffer == o.buffer && buffer_id == o.buffer_id &&
               write_epoch == o.write_epoch && clear_epoch == o.clear_epoch &&
               data_addr == o.data_addr && type == o.type &&
               ne[0] == o.ne[0] && ne[1] == o.ne[1] && ne[2] == o.ne[2] && ne[3] == o.ne[3] &&
               nb[0] == o.nb[0] && nb[1] == o.nb[1] && nb[2] == o.nb[2] && nb[3] == o.nb[3];
    }
};

struct AudioLfmSlabDesc {
    uint32_t kind = 0; // 1=encoder, 2=depthformer, 3=codec
    std::vector<AudioLfmTensorKey> tensors;
    std::vector<uint64_t> params;
    std::vector<ggml_backend_buffer_t> tracked_buffers;

    bool operator==(const AudioLfmSlabDesc& o) const noexcept {
        return kind == o.kind && params == o.params && tensors == o.tensors;
    }
};

struct AudioLfmModelSlab {
    AudioLfmSlabDesc desc;
    uint64_t slab_id = 0;
    size_t ion_bytes = 0;
    WhisperPackedSlab wslab;
    IonBuffer aux_ion;     // 1D F32 norms/biases, time-major conv_dw, packed stem conv2d/dw2d weights
    IonBuffer pad_w_ion;   // 64-aligned padded weights (DQ2 W8/BF16) for unaligned-N or 3D multi-slice heads
    std::vector<WhisperPackedMat> head_cb_mats; // Per-codebook [K, vocab_pad] mats for 3D batched output head
    struct LayerOffs {
        uint64_t ln1_w = 0;
        uint64_t attn_post_w = 0;
        uint64_t ln2_w = 0;
        uint64_t ffn_post_w = 0;
        uint64_t q_nw = 0;
        uint64_t k_nw = 0;
        uint64_t conv_dw_w = 0;
        WhisperPackedMat attn_gate_mat;
        bool has_padded_gate = false;
    };
    std::vector<LayerOffs> layer_offs;
    struct StemStageOffs {
        bool is_dw = false;
        uint64_t w_off = 0;
        uint64_t b_off = 0;
        uint64_t pw_w_off = 0;
        uint64_t pw_b_off = 0;
        uint32_t in_ch = 0;
        uint32_t out_ch = 0;
        uint32_t pw_k_pad = 0;
        uint32_t pw_oc_pad = 0;
        uint32_t k_pad = 0;
        uint32_t oc_pad = 0;
    };
    std::vector<StemStageOffs> stem_offs;
    uint64_t off_pre_enc_b = 0;
    uint64_t off_post_ln_w = 0;
    uint64_t off_mm0_w = 0;
    uint64_t off_mm0_b = 0;
    uint64_t off_mm1_b = 0;
    uint64_t off_mm3_b = 0;
    uint64_t off_proj_in_b = 0;
    uint64_t off_head_norm_w = 0;
    uint64_t off_out_proj_b = 0;
    WhisperPackedMat out_proj_mat;
    bool has_padded_out_proj = false;
    // Host-side cached tables for tiny embedding/FSQ lookups (all_known / depthformer / codec prologue)
    std::vector<float> host_embd_w;      // [n_cb, n_vocab, H]
    std::vector<float> host_out_embd_w;  // [n_cb, n_vocab, H_backbone]
    std::vector<float> host_mask_embd;   // [H]
    std::vector<float> host_quant_cb;    // [n_vocab_q, n_lvl]
    std::vector<float> host_quant_out_w; // [q_dim, n_cb * n_lvl]
    std::vector<float> host_quant_out_b; // [q_dim]
    std::vector<float> host_in_proj_w;   // [H, q_dim]
    std::vector<float> host_in_proj_b;   // [H]
    RopeFreqTable rope_table;
    uint32_t H = 0;
    uint32_t n_cb = 0;
    uint32_t n_vocab = 0;
    uint32_t vocab_pad = 0;
    uint32_t out_dim = 0;
    uint32_t out_dim_pad = 0;
    uint32_t kv_prefix = 0;
};

struct AudioLfmProg {
    uint64_t owner_slab_key = 0;
    uint64_t owner_slab_id = 0;
    size_t ion_bytes = 0;
    std::vector<detail::StaticProgram> progs;
    IonBuffer act_ion;
    IonBuffer state_ion;
    IonBuffer dyn_ion;
    uint64_t off_in = 0;
    uint64_t off_add_in = 0;
    uint64_t off_out = 0;
    uint64_t off_ds0_in = 0;
    uint64_t off_ds1_in = 0;
    uint64_t off_ds2_in = 0;
    uint64_t off_rope_cos = 0;
    uint64_t off_rope_sin = 0;
    uint64_t off_mask = 0;
    std::vector<uint64_t> conv_state_offs;
    std::vector<uint64_t> k_state_offs;
    std::vector<uint64_t> v_state_offs;
    uint32_t S = 0;
    uint32_t raw_frames = 0;
    uint32_t ds1_t = 0;
    uint32_t ds2_t = 0;
    uint32_t kv_bucket = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
};

struct ConformerBackendState {
    std::unordered_map<uint64_t, ConformerStftPlan> stft_plans;
    std::unordered_map<uint64_t, ConformerEncPlan> enc_plans;
    std::deque<uint64_t> enc_plan_lru;
    std::unordered_map<uint64_t, StreamConfEncPlan> stream_enc_plans;
    std::deque<uint64_t> stream_enc_plan_lru;
    std::unordered_map<uint64_t, SharedInputLinearBatchPlan> shared_lin_plans;
    std::deque<uint64_t> shared_lin_lru;
    std::unordered_map<uint64_t, RelPosConformerEncPlan> relpos_enc_plans;
    std::deque<uint64_t> relpos_enc_lru;
    std::unordered_map<uint64_t, AudioCausalModelSlab> audio_causal_slabs;
    std::unordered_map<uint64_t, AudioCausalDecProg> audio_causal_progs;
    std::deque<uint64_t> audio_causal_prog_lru;
    std::unordered_map<uint64_t, AudioCausalKvShadow> audio_kv_shadows;
    std::unordered_map<uint64_t, AudioDitCfmPlan> audio_dit_plans;
    std::deque<uint64_t> audio_dit_lru;
    std::unordered_map<uint64_t, AudioHybridModelSlab> audio_hybrid_slabs;
    std::unordered_map<uint64_t, AudioHybridProg> audio_hybrid_progs;
    std::deque<uint64_t> audio_hybrid_prog_lru;
    std::unordered_map<uint64_t, AudioHybridStateShadow> audio_hybrid_shadows;
    std::unordered_map<uint64_t, AudioUnrolledLstmPlan> audio_lstm_plans;
    std::deque<uint64_t> audio_lstm_lru;
    std::unordered_map<uint64_t, AudioVocoderGenPlan> audio_vocoder_plans;
    std::deque<uint64_t> audio_vocoder_lru;
    std::mutex audio_lfm_mu;
    uint64_t next_audio_lfm_slab_id = 1u;
    std::unordered_map<uint64_t, AudioLfmModelSlab> audio_lfm_slabs;
    std::deque<uint64_t> audio_lfm_slab_lru;
    std::unordered_map<uint64_t, AudioLfmProg> audio_lfm_progs;
    std::deque<uint64_t> audio_lfm_prog_lru;
    static constexpr size_t kMaxAudioLfmSlabs = 8u;
    static constexpr size_t kMaxAudioLfmProgs = 16u;
    static constexpr size_t kMaxAudioLfmIonBytes = 256ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxEncPlans = 8;
    static constexpr size_t kMaxAudioCausalProgs = 64;

    ConformerBackendState() { register_conformer_state(this); }
    ~ConformerBackendState() { unregister_conformer_state(this); }

    WhisperPackedSlab dec_wslab;
    std::vector<uint16_t> host_tok_embd_bf16;
    uint32_t host_tok_embd_rows = 0;
    uint32_t host_tok_embd_cols = 0;
    const ggml_tensor* host_tok_embd_tensor = nullptr;

    RopeFreqTable dec_rope_table;
    std::unordered_map<uint64_t, ConformerCrossKvPlan> cross_kv_plans;
    ConformerCrossKvCache cross_kv;
    ConformerSelfKvCache self_kv;

    std::unordered_map<uint64_t, ConformerDecProgEntry> dec_progs;
    std::deque<uint64_t> dec_prog_lru;
    static constexpr size_t kMaxDecProgs = 32;

    IonBuffer logits_ion;
};

inline ConformerBackendState& get_conformer_state(BackendContext& ctx) {
    auto& ws = get_whisper_state(ctx);
    if (!ws.conformer_state) {
        ws.conformer_state = std::make_shared<ConformerBackendState>();
    }
    return *ws.conformer_state;
}

} // namespace cv84x6::backend
