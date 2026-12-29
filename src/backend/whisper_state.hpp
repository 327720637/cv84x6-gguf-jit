#pragma once

#include "whisper.hpp"
#include "context.hpp"

#include <memory>

namespace cv84x6::backend {

struct ConformerBackendState;

constexpr uint8_t kTagWhisperPackW = 17u;
constexpr uint8_t kTagWhisperCrossK = 11u;
constexpr uint8_t kTagWhisperCrossV = 13u;
constexpr uint8_t kTagAudioConvW = 19u;

struct WhisperPackedMat {
    bool is_dq2 = false;
    uint8_t weight_tag = kTagWhisperPackW;
    uint32_t K = 0;
    uint32_t N_orig = 0;
    uint32_t N_pad = 0;
    uint32_t weight_bits = 0;
    uint32_t group_size = 32;
    uint16_t sym_zp_bf16 = 0;
    uint64_t w_offset = 0;
    uint64_t w_hi_offset = 0;
    uint64_t q_offset = 0;
};

struct WhisperPackedSlab {
    IonBuffer ion;
    std::unordered_map<uint64_t, WhisperPackedMat> entries;
    uint64_t key = 0;
};

struct WhisperConvStagePack {
    uint64_t w_offset = 0;
    uint32_t C_in_pad = 0;
    uint32_t C_out_pad = 0;
};

struct WhisperConvPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    detail::StaticProgram prog;
    IonBuffer weights_ion;
    IonBuffer act_ion;
    uint64_t off_x0_pad = 0;
    uint64_t off_out_lc = 0;
    uint64_t off_out_cl = 0;
    uint32_t stage0_padding = 0;
    uint32_t stage0_c_in = 0;
    uint32_t stage0_c_in_pad = 0;
    uint32_t stage0_l_in = 0;
    uint32_t out_len = 0;
    uint32_t out_c = 0;
    uint32_t out_c_pad = 0;
    std::vector<WhisperConvStagePack> stages;
};

struct WhisperEncPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    std::vector<detail::StaticProgram> progs; // 1 launch normally; auto-chunked to stay < 2^20 cmd_id limit on 1-core deep encoders
    WhisperPackedSlab wslab;
    IonBuffer conv1d_w_ion;
    IonBuffer conv2d_w_ion;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    bool has_conv1d_stem = false;
    bool has_conv2d_stem = false;
    bool has_mlp_head = false;
    uint64_t off_conv1d_in = 0;
    uint64_t off_conv2d_in = 0;
    uint64_t off_in_lc = 0;
    uint64_t off_enc_out = 0;
    uint64_t off_pe_bf16 = 0;
    uint64_t off_tail_mask = 0;
    uint32_t conv1d_pad0 = 0;
    uint32_t conv1d_c_in = 0;
    uint32_t conv1d_c_in_pad = 0;
    uint32_t conv1d_l_in = 0;
    uint32_t stem_n_chunks = 0;
    uint32_t stem_chunk_size = 0;
    uint32_t stem_n_mel = 0;
    uint32_t S = 0;
    uint32_t H = 0;
    uint32_t out_dim = 0;
    uint32_t avg_pool_k = 0;
    uint32_t avg_pool_s = 0;
    uint32_t avg_pool_out = 0;
};

struct WhisperCrossPlan {
    uint64_t hash = 0;
    uint32_t num_cores = 0;
    uint32_t core_start = 0;
    detail::StaticProgram prog;
    WhisperPackedSlab wslab;
    IonBuffer act_ion;
    uint64_t off_enc_in = 0;
    uint32_t S_enc = 0;
    uint32_t S_pad = 0;
    uint32_t H = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint64_t layer_kv_bytes = 0;
};

struct WhisperCrossKvCache {
    const ggml_tensor* kv_k_tensor = nullptr;
    const ggml_tensor* kv_v_tensor = nullptr;
    IonBuffer k_ion;
    IonBuffer v_ion;
    uint32_t n_layers = 0;
    uint32_t S_enc = 0;
    uint32_t S_pad = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint64_t layer_bytes = 0;
    bool valid = false;
};

struct WhisperSelfKvCache {
    const ggml_tensor* kv_k_tensor = nullptr;
    const ggml_tensor* kv_v_tensor = nullptr;
    IonBuffer k_ion;
    IonBuffer v_ion;
    uint32_t n_layers = 0;
    uint32_t n_ctx_stride = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint64_t layer_bytes = 0;
    bool valid = false;
};

struct WhisperDecProgEntry {
    detail::StaticProgram prog;
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_hidden_in = 0;
    uint64_t off_self_mask = 0;
    uint64_t off_cross_tail_mask = 0;
    uint32_t S_self_pad = 0;
    uint32_t B_kv_cross = 0;
    uint32_t vocab_pad = 0;
};

struct WhisperProfBucket {
    uint64_t calls = 0;
    uint64_t misses = 0;
    double compile_ms = 0.0;
    double host_in_ms = 0.0;
    double npu_ms = 0.0;
    double host_out_ms = 0.0;
};

struct WhisperBackendState {
    std::unordered_map<uint64_t, WhisperConvPlan> conv_plans;
    std::unordered_map<uint64_t, WhisperEncPlan> enc_plans;
    std::unordered_map<uint64_t, WhisperCrossPlan> cross_plans;

    // Optional profiling counters (active only when CV84X6_WHISPER_PROFILE=1)
    bool profile_enabled = env_flag("CV84X6_WHISPER_PROFILE");
    WhisperProfBucket prof_conv;
    WhisperProfBucket prof_enc;
    WhisperProfBucket prof_cross;
    std::unordered_map<uint32_t, WhisperProfBucket> prof_dec_by_m;

    ~WhisperBackendState() {
        if (!profile_enabled) return;
        auto dump = [](const char* tag, const WhisperProfBucket& b) {
            if (b.calls == 0) return;
            std::fprintf(stderr,
                         "[cv84x6-whisper-prof] %-8s calls=%llu misses=%llu "
                         "compile=%.2fms host_in=%.2fms(%.3f/c) npu=%.2fms(%.3f/c) host_out=%.2fms(%.3f/c)\n",
                         tag,
                         static_cast<unsigned long long>(b.calls),
                         static_cast<unsigned long long>(b.misses),
                         b.compile_ms,
                         b.host_in_ms, b.host_in_ms / b.calls,
                         b.npu_ms, b.npu_ms / b.calls,
                         b.host_out_ms, b.host_out_ms / b.calls);
        };
        dump("conv", prof_conv);
        dump("enc", prof_enc);
        dump("cross", prof_cross);
        for (const auto& [m, b] : prof_dec_by_m) {
            char tag[32];
            std::snprintf(tag, sizeof(tag), "dec_M%u", m);
            dump(tag, b);
        }
    }

    // Shared decoder weight slab + host token/pos embedding shadows
    WhisperPackedSlab dec_wslab;
    std::vector<uint8_t> host_d_te_raw;
    ggml_type host_d_te_type = GGML_TYPE_COUNT;
    const ggml_tensor* host_d_te_tensor = nullptr;
    std::vector<float> host_d_pe_f32;
    const ggml_tensor* host_d_pe_tensor = nullptr;

    // Static decoder programs keyed by (structural_hash, n_tokens, S_self_pad, kv_write_rem, cores)
    std::unordered_map<uint64_t, WhisperDecProgEntry> dec_progs;
    std::deque<uint64_t> dec_prog_lru;
    static constexpr size_t kMaxDecProgs = 32;

    // Persistent ION KV caches
    WhisperCrossKvCache cross_kv;
    WhisperSelfKvCache self_kv;

    // Zero-copy handoff fingerprints between Conv -> Encoder -> Cross-KV
    const void* last_conv_out_ptr = nullptr;
    uint64_t last_conv_out_sig = 0;
    uint64_t last_conv_plan_key = 0;

    const void* last_enc_out_ptr = nullptr;
    uint64_t last_enc_out_sig = 0;
    uint64_t last_enc_plan_key = 0;

    std::shared_ptr<ConformerBackendState> conformer_state;

    void reset() {
        conv_plans.clear();
        enc_plans.clear();
        cross_plans.clear();
        dec_progs.clear();
        dec_prog_lru.clear();
        dec_wslab.ion.release();
        dec_wslab.entries.clear();
        dec_wslab.key = 0;
        host_d_te_raw.clear();
        host_d_te_tensor = nullptr;
        host_d_pe_f32.clear();
        host_d_pe_tensor = nullptr;
        cross_kv.k_ion.release();
        cross_kv.v_ion.release();
        cross_kv.valid = false;
        self_kv.k_ion.release();
        self_kv.v_ion.release();
        self_kv.valid = false;
        last_conv_out_ptr = nullptr;
        last_enc_out_ptr = nullptr;
        conformer_state.reset();
    }
};

WhisperBackendState& get_whisper_state(BackendContext& ctx);
uint64_t whisper_buf_signature(const BufferContext* bctx, const ggml_tensor* t);
uint64_t whisper_vec_signature(const float* data, size_t n_floats);
bool build_whisper_weight_slab(BareRuntime& rt, ggml_backend_buffer_t w_ggml_buf, BufferContext* wbuf,
                               const std::vector<std::pair<const ggml_tensor*, uint32_t>>& reqs, uint64_t slab_key,
                               WhisperPackedSlab& out_slab);
const WhisperPackedMat& find_whisper_mat(const WhisperPackedSlab& slab, const BufferContext* wbuf,
                                         const ggml_tensor* t, uint32_t n_pad_req = 0);
void emit_whisper_linear(MultiCoreCmdBuffer& cmd, uint32_t M, uint64_t in_off, uint8_t out_tag, uint64_t out_off,
                         const WhisperPackedMat& mat, const BufferContext* wbuf, const ggml_tensor* bias_t,
                         MatMulPostAct post_act = MatMulPostAct::None);
void emit_whisper_qkv(MultiCoreCmdBuffer& cmd, uint32_t M, uint64_t in_off, uint64_t q_off, uint64_t k_off,
                      uint64_t v_off, const WhisperPackedMat& qm, const ggml_tensor* qb, const WhisperPackedMat& km,
                      const ggml_tensor* kb, const WhisperPackedMat& vm, const ggml_tensor* vb,
                      const BufferContext* wbuf);

} // namespace cv84x6::backend
