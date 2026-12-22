// ============================================================================
// Pure-DAG Audio / Encoder-Decoder (1D Conv + Bidirectional Encoder +
// Cross-KV Precompute + Autoregressive Enc-Dec Decoder) 1/2/4-Core Executor
// Included inside anonymous namespace of src/ggml_backend_cv84x6.cpp.
// ============================================================================

#ifdef CV84X6_ENABLE_BMLIB

constexpr uint8_t kTagWhisperPackW = 17u;
constexpr uint8_t kTagWhisperCrossK = 11u;
constexpr uint8_t kTagWhisperCrossV = 13u;

struct WhisperPackedMat {
    bool is_dq2 = false;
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
    IonBuffer act_ion;
    IonBuffer dyn_ion;
    uint64_t off_in_lc = 0;
    uint64_t off_enc_out = 0;
    uint64_t off_pe_bf16 = 0;
    uint64_t off_tail_mask = 0;
    uint32_t S = 0;
    uint32_t H = 0;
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
    }
};

inline WhisperBackendState& get_whisper_state(Cv84x6BackendContext& ctx) {
    if (!ctx.whisper_state_owner) {
        ctx.whisper_state_owner = std::make_shared<WhisperBackendState>();
    }
    return *static_cast<WhisperBackendState*>(ctx.whisper_state_owner.get());
}

uint64_t whisper_buf_signature(const Cv84x6BufferContext* bctx, const ggml_tensor* t) {
    if (!bctx || !t) return 0;
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes < 16u) return 0;
    uint64_t sample[4] = {0, 0, 0, 0};
    const uint64_t off = bctx->offset_of(t);
    bctx->read_raw(off, &sample[0], 16u);
    bctx->read_raw(off + nbytes - 16u, &sample[2], 16u);
    uint64_t h = 0x57484953504552ULL ^ nbytes;
    for (uint64_t v : sample) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

uint64_t whisper_vec_signature(const float* data, size_t n_floats) {
    const size_t nbytes = n_floats * sizeof(float);
    if (nbytes < 16u) return 0;
    uint64_t sample[4] = {0, 0, 0, 0};
    std::memcpy(&sample[0], data, 16u);
    std::memcpy(&sample[2], reinterpret_cast<const uint8_t*>(data) + nbytes - 16u, 16u);
    uint64_t h = 0x57484953504552ULL ^ nbytes;
    for (uint64_t v : sample) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

// Pack a list of 2D GGML weights from wbuf into a single contiguous 256B-aligned ION slab.
// Supports F16/BF16/F32 -> BF16 and Q8_0/Q5_0/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K -> lossless DQ2.
bool build_whisper_weight_slab(BareRuntime& rt,
                               ggml_backend_buffer_t w_ggml_buf,
                               Cv84x6BufferContext* wbuf,
                               const std::vector<std::pair<const ggml_tensor*, uint32_t>>& reqs,
                               uint64_t slab_key,
                               WhisperPackedSlab& out_slab) {
    if (out_slab.ion.valid() && out_slab.key == slab_key) {
        return true;
    }

    struct StagedItem {
        uint64_t src_off = 0;
        WhisperPackedMat meta;
        std::vector<uint8_t> w_bytes;
        std::vector<uint8_t> q_bytes;
    };

    std::unordered_map<uint64_t, size_t> seen;
    std::vector<StagedItem> items;
    items.reserve(reqs.size());

    for (const auto& [t, n_pad_req] : reqs) {
        if (!t) continue;
        if (t->buffer != w_ggml_buf) return false;
        const uint64_t src_off = wbuf->offset_of(t);
        const uint32_t K = static_cast<uint32_t>(t->ne[0]);
        const uint32_t N = static_cast<uint32_t>(t->ne[1]);
        const uint32_t N_pad = (n_pad_req >= N && n_pad_req > 0) ? n_pad_req : align_up(N, 16u);
        const uint64_t map_key = src_off ^ (static_cast<uint64_t>(N_pad) << 40);
        if (seen.count(map_key)) continue;
        seen[map_key] = items.size();

        StagedItem item;
        item.src_off = map_key;
        item.meta.K = K;
        item.meta.N_orig = N;
        item.meta.N_pad = N_pad;

        const size_t raw_bytes = ggml_nbytes(t);
        std::vector<uint8_t> raw(raw_bytes);
        wbuf->read_raw(src_off, raw.data(), raw_bytes);

        if (t->type == GGML_TYPE_F16) {
            item.meta.is_dq2 = false;
            std::vector<uint16_t> bf(static_cast<size_t>(N_pad) * K, 0u);
            const auto* src16 = reinterpret_cast<const uint16_t*>(raw.data());
            detail::round_half_weights(src16, bf.data(), static_cast<size_t>(N) * K);
            item.w_bytes.resize(bf.size() * sizeof(uint16_t));
            std::memcpy(item.w_bytes.data(), bf.data(), item.w_bytes.size());
        } else if (t->type == GGML_TYPE_BF16) {
            item.meta.is_dq2 = false;
            item.w_bytes.assign(static_cast<size_t>(N_pad) * K * sizeof(uint16_t), 0u);
            std::memcpy(item.w_bytes.data(), raw.data(), static_cast<size_t>(N) * K * sizeof(uint16_t));
        } else if (t->type == GGML_TYPE_F32) {
            item.meta.is_dq2 = false;
            std::vector<uint16_t> bf(static_cast<size_t>(N_pad) * K, 0u);
            const auto* src32 = reinterpret_cast<const float*>(raw.data());
            f32_to_bf16_vec(src32, bf.data(), static_cast<size_t>(N) * K);
            item.w_bytes.resize(bf.size() * sizeof(uint16_t));
            std::memcpy(item.w_bytes.data(), bf.data(), item.w_bytes.size());
        } else if (t->type == GGML_TYPE_Q5_0) {
            Dq2PackedWeight pk = repack_q5_0_to_dq2(raw.data(), N, K, /*compact_w5=*/true,
                                                    /*compact_sym_scale=*/true, N_pad);
            item.meta.is_dq2 = true;
            item.meta.weight_bits = pk.weight_bits;
            item.meta.group_size = pk.group_size;
            item.meta.sym_zp_bf16 = pk.sym_zp_bf16;
            item.w_bytes = std::move(pk.weights);
            if (pk.has_sym_scale_2b()) {
                item.q_bytes.resize(pk.scale_bf16.size() * sizeof(uint16_t));
                std::memcpy(item.q_bytes.data(), pk.scale_bf16.data(), item.q_bytes.size());
            } else {
                item.q_bytes.resize(pk.scale_zp.size() * sizeof(uint32_t));
                std::memcpy(item.q_bytes.data(), pk.scale_zp.data(), item.q_bytes.size());
            }
        } else {
            GgmlType gt{};
            if (!map_ggml_quant_type(t->type, gt)) return false;
            GgufTensorInfo info;
            info.name = t->name;
            info.ndim = 2;
            info.gguf_dims = {K, N};
            info.shape = {N, K};
            info.type = gt;
            info.nbytes = raw_bytes;
            info.data = raw.data();
            RepackOptions ropts;
            ropts.compact_q5k = true;
            ropts.compact_q6k = true;
            ropts.compact_sym_scale = !env_flag("CV84X6_DISABLE_SYM_SCALE_2B") &&
                                      (gt == GgmlType::Q4_0 || gt == GgmlType::Q8_0);
            const int n_thr = std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency()));
            Dq2PackedWeight pk = repack_tensor_to_dq2_parallel(info, n_thr, ropts);
            item.meta.is_dq2 = true;
            item.meta.weight_bits = pk.weight_bits;
            item.meta.group_size = pk.group_size;
            item.meta.sym_zp_bf16 = pk.sym_zp_bf16;

            if (N_pad == N) {
                item.w_bytes = std::move(pk.weights);
                if (pk.has_sym_scale_2b()) {
                    item.q_bytes.resize(pk.scale_bf16.size() * sizeof(uint16_t));
                    std::memcpy(item.q_bytes.data(), pk.scale_bf16.data(), item.q_bytes.size());
                } else {
                    item.q_bytes.resize(pk.scale_zp.size() * sizeof(uint32_t));
                    std::memcpy(item.q_bytes.data(), pk.scale_zp.data(), item.q_bytes.size());
                }
            } else {
                // Zero-pad trailing rows [N .. N_pad) for non-multiple-of-16 vocab heads
                const size_t p0_row = pk.plane0_k_bytes();
                const size_t p1_row = pk.plane1_k_bytes();
                item.w_bytes.assign(static_cast<size_t>(N_pad) * (p0_row + p1_row), 0u);
                std::memcpy(item.w_bytes.data(), pk.weights.data(), static_cast<size_t>(N) * p0_row);
                if (p1_row > 0) {
                    std::memcpy(item.w_bytes.data() + static_cast<size_t>(N_pad) * p0_row,
                                pk.weights.data() + static_cast<size_t>(N) * p0_row,
                                static_cast<size_t>(N) * p1_row);
                }
                const size_t ng = K / pk.group_size;
                if (pk.has_sym_scale_2b()) {
                    item.q_bytes.assign(static_cast<size_t>(N_pad) * ng * sizeof(uint16_t), 0u);
                    std::memcpy(item.q_bytes.data(), pk.scale_bf16.data(),
                                pk.scale_bf16.size() * sizeof(uint16_t));
                } else {
                    item.q_bytes.assign(static_cast<size_t>(N_pad) * ng * sizeof(uint32_t), 0u);
                    std::memcpy(item.q_bytes.data(), pk.scale_zp.data(),
                                pk.scale_zp.size() * sizeof(uint32_t));
                }
            }
        }
        items.push_back(std::move(item));
    }

    uint64_t total_bytes = 0;
    for (auto& it : items) {
        total_bytes = align_up_sz(static_cast<size_t>(total_bytes), 256u);
        it.meta.w_offset = total_bytes;
        if (it.meta.is_dq2 && (it.meta.weight_bits == 5u || it.meta.weight_bits == 6u)) {
            const uint64_t p0_bytes = static_cast<uint64_t>(it.meta.N_pad) * (it.meta.K / 2u);
            it.meta.w_hi_offset = it.meta.w_offset + p0_bytes;
        }
        total_bytes += it.w_bytes.size();
        if (!it.q_bytes.empty()) {
            total_bytes = align_up_sz(static_cast<size_t>(total_bytes), 256u);
            it.meta.q_offset = total_bytes;
            total_bytes += it.q_bytes.size();
        }
    }
    total_bytes = align_up_sz(static_cast<size_t>(std::max<uint64_t>(total_bytes, 4096ULL)), 4096u);

    out_slab.ion.release();
    out_slab.entries.clear();
    out_slab.ion = rt.alloc_ion(static_cast<size_t>(total_bytes));
    for (const auto& it : items) {
        out_slab.ion.upload(it.w_bytes.data(), it.w_bytes.size(), it.meta.w_offset);
        if (!it.q_bytes.empty()) {
            out_slab.ion.upload(it.q_bytes.data(), it.q_bytes.size(), it.meta.q_offset);
        }
        out_slab.entries[it.src_off] = it.meta;
    }
    out_slab.key = slab_key;
    return true;
}

const WhisperPackedMat& find_whisper_mat(const WhisperPackedSlab& slab,
                                         const Cv84x6BufferContext* wbuf,
                                         const ggml_tensor* t,
                                         uint32_t n_pad_req = 0) {
    const uint32_t N = static_cast<uint32_t>(t->ne[1]);
    const uint32_t N_pad = (n_pad_req >= N && n_pad_req > 0) ? n_pad_req : align_up(N, 16u);
    const uint64_t key = wbuf->offset_of(t) ^ (static_cast<uint64_t>(N_pad) << 40);
    return slab.entries.at(key);
}

// Emit either a BF16 dense or DQ2 quantized linear projection (+ optional F32 bias + optional GELU).
void emit_whisper_linear(MultiCoreCmdBuffer& cmd,
                         uint32_t M,
                         uint64_t in_off,
                         uint8_t out_tag, uint64_t out_off,
                         const WhisperPackedMat& mat,
                         const Cv84x6BufferContext* wbuf,
                         const ggml_tensor* bias_t,
                         MatMulPostAct post_act = MatMulPostAct::None) {
    if (!mat.is_dq2) {
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = mat.K;
        mm.N = mat.N_pad;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.tag_output = out_tag;
        mm.offset_output = out_off;
        mm.tag_weight = kTagWhisperPackW;
        mm.offset_weight = mat.w_offset;
        mm.has_bias = (bias_t != nullptr);
        mm.tag_bias = kTagLayerWeights;
        mm.offset_bias = bias_t ? wbuf->offset_of(bias_t) : 0ULL;
        mm.post_act = post_act;
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(0x18);
        return;
    }

    if (bias_t != nullptr) {
        Dq2MultiMatMulConfig mm;
        mm.M = M;
        mm.K = mat.K;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.emit_barriers = false;
        Dq2MultiProjSpec pr;
        pr.N = mat.N_pad;
        pr.group_size = mat.group_size;
        pr.weight_bits = mat.weight_bits;
        pr.weight_signed = false;
        pr.sym_zp_bf16 = mat.sym_zp_bf16;
        pr.tag_output = out_tag;
        pr.offset_output = out_off;
        pr.tag_weight = kTagWhisperPackW;
        pr.offset_weight = mat.w_offset;
        pr.offset_weight_hi = mat.w_hi_offset;
        pr.tag_scale_zp = kTagWhisperPackW;
        pr.offset_scale_zp = mat.q_offset;
        pr.has_bias = true;
        pr.tag_bias = kTagLayerWeights;
        pr.offset_bias = wbuf->offset_of(bias_t);
        mm.projs.push_back(pr);
        emit_dq2_multi_matmul_4core(cmd, mm);
    } else {
        Dq2MatMulConfig mm;
        mm.M = M;
        mm.K = mat.K;
        mm.N = mat.N_pad;
        mm.group_size = mat.group_size;
        mm.weight_bits = mat.weight_bits;
        mm.weight_signed = false;
        mm.sym_zp_bf16 = mat.sym_zp_bf16;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.tag_output = out_tag;
        mm.offset_output = out_off;
        mm.tag_weight = kTagWhisperPackW;
        mm.offset_weight = mat.w_offset;
        mm.offset_weight_hi = mat.w_hi_offset;
        mm.tag_scale_zp = kTagWhisperPackW;
        mm.offset_scale_zp = mat.q_offset;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    }
    cmd.emit_all_cores_barrier(0x18);

    if (post_act != MatMulPostAct::None) {
        GeluConfig gc;
        gc.M = M;
        gc.N = mat.N_pad;
        gc.gelu_erf = (post_act == MatMulPostAct::GeluErf);
        gc.tag_input = out_tag;
        gc.tag_output = out_tag;
        gc.offset_input = out_off;
        gc.offset_output = out_off;
        gc.emit_end_barrier = true;
        gc.barrier_msg_id = 0x18;
        emit_gelu_4core(cmd, gc);
    }
}

// Emit fused Q + K + V projections (uses shared-input multi-proj for DQ2, 3 BF16 matmuls for BF16).
void emit_whisper_qkv(MultiCoreCmdBuffer& cmd,
                      uint32_t M,
                      uint64_t in_off,
                      uint64_t q_off, uint64_t k_off, uint64_t v_off,
                      const WhisperPackedMat& qm, const ggml_tensor* qb,
                      const WhisperPackedMat& km, const ggml_tensor* kb,
                      const WhisperPackedMat& vm, const ggml_tensor* vb,
                      const Cv84x6BufferContext* wbuf) {
    if (qm.is_dq2 && km.is_dq2 && vm.is_dq2) {
        Dq2MultiMatMulConfig mm;
        mm.M = M;
        mm.K = qm.K;
        mm.tag_input = kTagActNeuron;
        mm.offset_input = in_off;
        mm.emit_barriers = false;
        auto add_p = [&](const WhisperPackedMat& m, const ggml_tensor* b, uint64_t o) {
            Dq2MultiProjSpec pr;
            pr.N = m.N_pad;
            pr.group_size = m.group_size;
            pr.weight_bits = m.weight_bits;
            pr.weight_signed = false;
            pr.sym_zp_bf16 = m.sym_zp_bf16;
            pr.tag_output = kTagActNeuron;
            pr.offset_output = o;
            pr.tag_weight = kTagWhisperPackW;
            pr.offset_weight = m.w_offset;
            pr.offset_weight_hi = m.w_hi_offset;
            pr.tag_scale_zp = kTagWhisperPackW;
            pr.offset_scale_zp = m.q_offset;
            pr.has_bias = (b != nullptr);
            pr.tag_bias = kTagLayerWeights;
            pr.offset_bias = b ? wbuf->offset_of(b) : 0ULL;
            mm.projs.push_back(pr);
        };
        add_p(qm, qb, q_off);
        add_p(km, kb, k_off);
        add_p(vm, vb, v_off);
        emit_dq2_multi_matmul_4core(cmd, mm);
        cmd.emit_all_cores_barrier(0x18);
        return;
    }
    emit_whisper_linear(cmd, M, in_off, kTagActNeuron, q_off, qm, wbuf, qb);
    emit_whisper_linear(cmd, M, in_off, kTagActNeuron, k_off, km, wbuf, kb);
    emit_whisper_linear(cmd, M, in_off, kTagActNeuron, v_off, vm, wbuf, vb);
}

// ============================================================================
// Executor 1: Conv1D Stem (2x Conv1D + Bias + GELU on 1/2/4-core NPU)
// ============================================================================

enum ggml_status execute_matched_conv1d_stem(Cv84x6BackendContext& ctx,
                                             const MatchedConv1dStemGraph& g) {
    if (g.stages.empty() || !g.input_tensor || !g.output_tensor) return GGML_STATUS_FAILED;
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = g.stages[0].weight->buffer;
    Cv84x6BufferContext* wbuf = g_buf_reg().find(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& s : g.stages) {
        if (s.weight->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        if (s.bias && s.bias->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    }

    auto& ws = get_whisper_state(ctx);

    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);
    auto it = ws.conv_plans.find(pkey);
    if (it == ws.conv_plans.end()) {
        WhisperConvPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.stage0_padding = g.stages[0].padding;
        plan.stage0_c_in = g.stages[0].in_channels;
        plan.stage0_c_in_pad = align_up(g.stages[0].in_channels, 16u);
        plan.stage0_l_in = g.stages[0].in_len;
        plan.out_len = g.stages.back().out_len;
        plan.out_c = g.stages.back().out_channels;
        plan.out_c_pad = align_up(plan.out_c, 16u);

        // Pack all stage weights [K_w, C_out_pad, C_in_pad] BF16 into one ION slab
        std::vector<std::vector<uint16_t>> packed_w(g.stages.size());
        uint64_t w_total = 0;
        plan.stages.resize(g.stages.size());
        for (size_t i = 0; i < g.stages.size(); ++i) {
            const auto& s = g.stages[i];
            const uint32_t cin_p = align_up(s.in_channels, 16u);
            const uint32_t cout_p = align_up(s.out_channels, 16u);
            plan.stages[i].C_in_pad = cin_p;
            plan.stages[i].C_out_pad = cout_p;
            const size_t raw_bytes = ggml_nbytes(s.weight);
            std::vector<uint8_t> raw(raw_bytes);
            wbuf->read_raw(wbuf->offset_of(s.weight), raw.data(), raw_bytes);
            if (s.weight->type == GGML_TYPE_F16) {
                packed_w[i] = pack_conv1d_weight_f16_to_bf16(
                    reinterpret_cast<const uint16_t*>(raw.data()),
                    s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
            } else if (s.weight->type == GGML_TYPE_F32) {
                packed_w[i] = pack_conv1d_weight_f32_to_bf16(
                    reinterpret_cast<const float*>(raw.data()),
                    s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
            } else {
                // BF16 source: unpack via bf16_to_f32 -> pack
                const auto* src_bf = reinterpret_cast<const uint16_t*>(raw.data());
                std::vector<float> tmp_f32(raw_bytes / 2u);
                bf16_to_f32_vec(src_bf, tmp_f32.data(), tmp_f32.size());
                packed_w[i] = pack_conv1d_weight_f32_to_bf16(
                    tmp_f32.data(), s.kernel_size, s.in_channels, s.out_channels, cin_p, cout_p);
            }
            w_total = align_up_sz(static_cast<size_t>(w_total), 256u);
            plan.stages[i].w_offset = w_total;
            w_total += packed_w[i].size() * sizeof(uint16_t);
        }
        w_total = align_up_sz(static_cast<size_t>(std::max<uint64_t>(w_total, 4096ULL)), 4096u);
        plan.weights_ion = rt->alloc_ion(static_cast<size_t>(w_total));
        for (size_t i = 0; i < g.stages.size(); ++i) {
            plan.weights_ion.upload(packed_w[i].data(), packed_w[i].size() * sizeof(uint16_t),
                                    plan.stages[i].w_offset);
        }

        // Plan activation buffers in act_ion: one padded buffer per stage + final CL transpose buffer
        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        std::vector<uint64_t> buf_offs(g.stages.size() + 1u, 0ULL);
        for (size_t i = 0; i < g.stages.size(); ++i) {
            const auto& s = g.stages[i];
            uint32_t l_out = 0, pad_r = 0, l_pad = 0;
            plan_conv1d_input_padding(s.in_len, s.kernel_size, s.stride, s.padding, s.dilation,
                                      l_out, pad_r, l_pad);
            buf_offs[i] = alloc_bf16(static_cast<uint64_t>(l_pad) * plan.stages[i].C_in_pad);
        }
        buf_offs[g.stages.size()] = alloc_bf16(static_cast<uint64_t>(plan.out_len) * plan.out_c_pad);
        plan.off_x0_pad = buf_offs[0];
        plan.off_out_lc = buf_offs[g.stages.size()];
        plan.off_out_cl = alloc_bf16(static_cast<uint64_t>(plan.out_c_pad) * plan.out_len);
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(std::max<uint64_t>(act_cur, 4096ULL)));

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        for (size_t i = 0; i < g.stages.size(); ++i) {
            const auto& s = g.stages[i];
            Conv1dConfig cc;
            cc.L_in = s.in_len;
            cc.C_in = plan.stages[i].C_in_pad;
            cc.C_out = plan.stages[i].C_out_pad;
            cc.kernel_size = s.kernel_size;
            cc.stride = s.stride;
            cc.padding = s.padding;
            cc.dilation = s.dilation;
            cc.tag_input = kTagActNeuron;
            cc.offset_input = buf_offs[i];
            cc.tag_output = kTagActNeuron;
            cc.offset_output = buf_offs[i + 1u];
            cc.out_row_offset = (i + 1u < g.stages.size()) ? g.stages[i + 1u].padding : 0u;
            cc.tag_weight = kTagWhisperPackW;
            cc.offset_weight = plan.stages[i].w_offset;
            cc.has_bias = (s.bias != nullptr);
            cc.tag_bias = kTagLayerWeights;
            cc.offset_bias = s.bias ? wbuf->offset_of(s.bias) : 0ULL;
            cc.post_act = s.has_gelu
                              ? (s.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh)
                              : MatMulPostAct::None;
            cc.auto_zero_pad_rows = true;
            cc.emit_barriers = false;
            emit_conv1d_4core(cmd, cc);
            cmd.emit_all_cores_barrier(0x18);
        }

        // Also transpose final [L_out, C_out_pad] -> [C_out_pad, L_out] on NPU for GGML embd_conv output!
        Transpose2dBf16Config tc;
        tc.rows = plan.out_len;
        tc.cols = plan.out_c_pad;
        tc.tag_input = kTagActNeuron;
        tc.offset_input = plan.off_out_lc;
        tc.tag_output = kTagActNeuron;
        tc.offset_output = plan.off_out_cl;
        tc.emit_end_barrier = true;
        tc.barrier_msg_id = 0x18;
        emit_transpose_2d_4core(cmd, tc);

        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = ws.conv_plans.emplace(pkey, std::move(plan)).first;
    }

    auto& plan = it->second;

    // Read mel input [C_in, L_in] F32 (ne[0]=L_in, ne[1]=C_in) -> transpose to [L_in, C_in_pad] BF16
    std::vector<float> mel_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
    const uint32_t L_in = plan.stage0_l_in;
    const uint32_t C_in = plan.stage0_c_in;
    const uint32_t C_in_pad = plan.stage0_c_in_pad;
    std::vector<uint16_t> x0_bf16(static_cast<size_t>(L_in) * C_in_pad, 0u);
    for (uint32_t c = 0; c < C_in; ++c) {
        const float* src_row = mel_f32.data() + static_cast<size_t>(c) * L_in;
        for (uint32_t t = 0; t < L_in; ++t) {
            x0_bf16[static_cast<size_t>(t) * C_in_pad + c] = f32_to_bf16(src_row[t]);
        }
    }
    const uint64_t x0_data_off = plan.off_x0_pad +
                                 static_cast<uint64_t>(plan.stage0_padding) * C_in_pad * sizeof(uint16_t);
    plan.act_ion.upload(x0_bf16.data(), x0_bf16.size() * sizeof(uint16_t), x0_data_off);

    MultiFullnetRequest req;
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({plan.weights_ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    // Write channel-major F32 output [C_out, L_out] into GGML output tensor
    const size_t cl_elems = static_cast<size_t>(plan.out_c) * plan.out_len;
    std::vector<uint16_t> out_bf16(cl_elems);
    plan.act_ion.download(out_bf16.data(), cl_elems * sizeof(uint16_t), plan.off_out_cl);
    std::vector<float> out_f32(cl_elems);
    bf16_to_f32_vec(out_bf16.data(), out_f32.data(), cl_elems);
    store_f32_to_tensor(g.output_tensor, out_f32);

    // Record zero-copy handoff signature for the immediately following encoder graph
    ws.last_conv_out_ptr = g.output_tensor->data;
    ws.last_conv_out_sig = whisper_vec_signature(out_f32.data(), cl_elems);
    ws.last_conv_plan_key = pkey;

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

// ============================================================================
// Executor 2: Bidirectional Audio Transformer Encoder (1-Launch 1/2/4-core)
// ============================================================================

enum ggml_status execute_matched_audio_encoder(Cv84x6BackendContext& ctx,
                                               const MatchedAudioEncoderGraph& g) {
    if (g.layers.empty() || !g.input_tensor || !g.output_tensor) return GGML_STATUS_FAILED;
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = g.layers[0].ln1_w->buffer;
    Cv84x6BufferContext* wbuf = g_buf_reg().find(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& ly : g.layers) {
        if (ly.ln1_w->buffer != w_ggml_buf || ly.q_w->buffer != w_ggml_buf ||
            ly.k_w->buffer != w_ggml_buf || ly.v_w->buffer != w_ggml_buf ||
            ly.o_w->buffer != w_ggml_buf || ly.ln2_w->buffer != w_ggml_buf ||
            ly.fc1_w->buffer != w_ggml_buf || ly.fc2_w->buffer != w_ggml_buf) {
            return GGML_STATUS_FAILED;
        }
    }
    if (g.pos_embd && g.pos_embd->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    if (g.final_ln_w && g.final_ln_w->buffer != w_ggml_buf) return GGML_STATUS_FAILED;

    auto& ws = get_whisper_state(ctx);

    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);
    auto it = ws.enc_plans.find(pkey);
    if (it == ws.enc_plans.end()) {
        WhisperEncPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.S = g.S;
        plan.H = g.hidden_size;

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 6u);
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.q_w, 0});
            wreqs.push_back({ly.k_w, 0});
            wreqs.push_back({ly.v_w, 0});
            wreqs.push_back({ly.o_w, 0});
            wreqs.push_back({ly.fc1_w, 0});
            wreqs.push_back({ly.fc2_w, 0});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return GGML_STATUS_FAILED;
        }

        uint32_t S_pad = 0, B_kv = 0;
        plan_audio_attn_scratch(g.S, g.head_dim, S_pad, B_kv);

        uint32_t max_ffn = 0;
        for (const auto& ly : g.layers) max_ffn = std::max(max_ffn, ly.ffn_size);

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        const uint64_t off_hidden = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_norm = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_q = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_k = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_v = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_k_hm = alloc_bf16(static_cast<uint64_t>(g.n_heads) * S_pad * g.head_dim);
        const uint64_t off_v_hm = alloc_bf16(static_cast<uint64_t>(g.n_heads) * S_pad * g.head_dim);
        const uint64_t off_attn_out = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_proj_tmp = alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size);
        const uint64_t off_ffn_mid = alloc_bf16(static_cast<uint64_t>(g.S) * max_ffn);
        const uint64_t off_enc_out = g.final_ln_w
                                         ? alloc_bf16(static_cast<uint64_t>(g.S) * g.hidden_size)
                                         : off_hidden;
        plan.off_in_lc = off_hidden;
        plan.off_enc_out = off_enc_out;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        // Dynamic/static side buffer: tail mask [1, B_kv] F32 + optional pos_embd [S, H] BF16
        uint64_t dyn_cur = 0;
        plan.off_tail_mask = dyn_cur;
        dyn_cur += align_up_sz(static_cast<size_t>(B_kv) * sizeof(float), 4096u);
        if (g.pos_embd) {
            plan.off_pe_bf16 = dyn_cur;
            dyn_cur += align_up_sz(static_cast<size_t>(g.S) * g.hidden_size * sizeof(uint16_t), 4096u);
        }
        plan.dyn_ion = rt->alloc_ion(static_cast<size_t>(dyn_cur));

        // Upload tail mask once
        std::vector<float> tmask(B_kv, 0.0f);
        if (S_pad > g.S) {
            const uint32_t valid_tail = g.S - (S_pad - B_kv);
            for (uint32_t j = valid_tail; j < B_kv; ++j) tmask[j] = -1e9f;
        }
        plan.dyn_ion.upload(tmask.data(), tmask.size() * sizeof(float), plan.off_tail_mask);

        // Upload pos_embd BF16 once
        if (g.pos_embd) {
            const size_t pe_elems = static_cast<size_t>(g.S) * g.hidden_size;
            std::vector<float> pe_f32(pe_elems);
            wbuf->read_raw(wbuf->offset_of(g.pos_embd) + g.pos_embd_byte_offset,
                           pe_f32.data(), pe_elems * sizeof(float));
            std::vector<uint16_t> pe_bf16(pe_elems);
            f32_to_bf16_vec(pe_f32.data(), pe_bf16.data(), pe_elems);
            plan.dyn_ion.upload(pe_bf16.data(), pe_elems * sizeof(uint16_t), plan.off_pe_bf16);
        }

        // Build Bidirectional Encoder StaticProgram(s).
        // Hardware cmd_id_dep is 20-bit (max 1,048,575). Auto-flush to a new launch chunk
        // whenever any core exceeds 400k BDC or GDMA descriptors (stays 1-launch for tiny/base/4-core turbo,
        // and safely chunks 1-core deep 32-layer encoders without 20-bit counter wrap or mbox timeout!).
        constexpr uint32_t kMaxEncChunkCmds = 400000u;
        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        auto flush_enc_chunk = [&]() {
            cmd.finalize();
            plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt->topology());
            cmd.emit_all_cores_barrier(0x18);
        };
        auto chunk_exceeds_limit = [&]() {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxEncChunkCmds ||
                    cmd.core(c).gdma_cmd_count() >= kMaxEncChunkCmds) {
                    return true;
                }
            }
            return false;
        };

        if (g.pos_embd) {
            ResidualAddConfig ra;
            ra.M = g.S;
            ra.hidden = g.hidden_size;
            ra.tag_a = kTagActNeuron;
            ra.offset_a = off_hidden;
            ra.tag_b = 10u;
            ra.offset_b = plan.off_pe_bf16;
            ra.tag_output = kTagActNeuron;
            ra.offset_output = off_hidden;
            ra.emit_end_barrier = true;
            ra.barrier_msg_id = 0x18;
            emit_residual_add_4core(cmd, ra);
        }

        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];

            if (il == 0) {
                LayerNormConfig ln;
                ln.M = g.S;
                ln.hidden = g.hidden_size;
                ln.eps = ly.ln1_eps;
                ln.has_bias = (ly.ln1_b != nullptr);
                ln.tag_input = kTagActNeuron;
                ln.offset_input = off_hidden;
                ln.tag_weight = kTagLayerWeights;
                ln.offset_weight = wbuf->offset_of(ly.ln1_w);
                ln.tag_bias = kTagLayerWeights;
                ln.offset_bias = ly.ln1_b ? wbuf->offset_of(ly.ln1_b) : 0ULL;
                ln.tag_output = kTagActNeuron;
                ln.offset_output = off_norm;
                ln.emit_end_barrier = true;
                ln.barrier_msg_id = 0x18;
                emit_layernorm_4core(cmd, ln);
            } else {
                ResidualLayerNormConfig rln;
                rln.M = g.S;
                rln.hidden = g.hidden_size;
                rln.eps = ly.ln1_eps;
                rln.has_bias = (ly.ln1_b != nullptr);
                rln.tag_a = kTagActNeuron;
                rln.offset_a = off_hidden;
                rln.tag_b = kTagActNeuron;
                rln.offset_b = off_proj_tmp;
                rln.tag_weight = kTagLayerWeights;
                rln.offset_weight = wbuf->offset_of(ly.ln1_w);
                rln.tag_bias = kTagLayerWeights;
                rln.offset_bias = ly.ln1_b ? wbuf->offset_of(ly.ln1_b) : 0ULL;
                rln.tag_hidden_out = kTagActNeuron;
                rln.offset_hidden_out = off_hidden;
                rln.tag_norm_out = kTagActNeuron;
                rln.offset_norm_out = off_norm;
                rln.emit_end_barrier = true;
                rln.barrier_msg_id = 0x18;
                emit_residual_layernorm_4core(cmd, rln);
            }

            emit_whisper_qkv(cmd, g.S, off_norm, off_q, off_k, off_v,
                             find_whisper_mat(plan.wslab, wbuf, ly.q_w), ly.q_b,
                             find_whisper_mat(plan.wslab, wbuf, ly.k_w), ly.k_b,
                             find_whisper_mat(plan.wslab, wbuf, ly.v_w), ly.v_b, wbuf);

            AudioAttentionConfig ac;
            ac.S_q = g.S;
            ac.S_kv = g.S;
            ac.n_heads = g.n_heads;
            ac.head_dim = g.head_dim;
            ac.attn_scale = ly.attn_scale;
            ac.q_scale = ly.q_scale;
            ac.k_scale = ly.k_scale;
            ac.kv_already_head_major = false;
            ac.write_kv_to_cache = false;
            ac.has_attn_mask = false;
            ac.tag_act = kTagActNeuron;
            ac.offset_q = off_q;
            ac.offset_k_in = off_k;
            ac.offset_v_in = off_v;
            ac.offset_out = off_attn_out;
            ac.tag_kv_k = kTagActNeuron;
            ac.tag_kv_v = kTagActNeuron;
            ac.offset_kv_k = off_k_hm;
            ac.offset_kv_v = off_v_hm;
            ac.tag_mask = 10u;
            ac.offset_mask = plan.off_tail_mask;
            ac.emit_end_barrier = true;
            ac.barrier_msg_id = 0x18;
            emit_audio_attn_4core(cmd, ac);

            emit_whisper_linear(cmd, g.S, off_attn_out, kTagActNeuron, off_proj_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.o_w), wbuf, ly.o_b);

            ResidualLayerNormConfig rln2;
            rln2.M = g.S;
            rln2.hidden = g.hidden_size;
            rln2.eps = ly.ln2_eps;
            rln2.has_bias = (ly.ln2_b != nullptr);
            rln2.tag_a = kTagActNeuron;
            rln2.offset_a = off_hidden;
            rln2.tag_b = kTagActNeuron;
            rln2.offset_b = off_proj_tmp;
            rln2.tag_weight = kTagLayerWeights;
            rln2.offset_weight = wbuf->offset_of(ly.ln2_w);
            rln2.tag_bias = kTagLayerWeights;
            rln2.offset_bias = ly.ln2_b ? wbuf->offset_of(ly.ln2_b) : 0ULL;
            rln2.tag_hidden_out = kTagActNeuron;
            rln2.offset_hidden_out = off_hidden;
            rln2.tag_norm_out = kTagActNeuron;
            rln2.offset_norm_out = off_norm;
            rln2.emit_end_barrier = true;
            rln2.barrier_msg_id = 0x18;
            emit_residual_layernorm_4core(cmd, rln2);

            emit_whisper_linear(cmd, g.S, off_norm, kTagActNeuron, off_ffn_mid,
                                find_whisper_mat(plan.wslab, wbuf, ly.fc1_w), wbuf, ly.fc1_b,
                                ly.gelu_erf ? MatMulPostAct::GeluErf : MatMulPostAct::GeluTanh);
            emit_whisper_linear(cmd, g.S, off_ffn_mid, kTagActNeuron, off_proj_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.fc2_w), wbuf, ly.fc2_b);

            if (il + 1 < g.layers.size() && chunk_exceeds_limit()) {
                flush_enc_chunk();
            }
        }

        if (g.final_ln_w) {
            ResidualLayerNormConfig rln_f;
            rln_f.M = g.S;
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
            rln_f.offset_norm_out = off_enc_out;
            rln_f.emit_end_barrier = true;
            rln_f.barrier_msg_id = 0x18;
            emit_residual_layernorm_4core(cmd, rln_f);
        } else {
            ResidualAddConfig ra_f;
            ra_f.M = g.S;
            ra_f.hidden = g.hidden_size;
            ra_f.tag_a = kTagActNeuron;
            ra_f.offset_a = off_hidden;
            ra_f.tag_b = kTagActNeuron;
            ra_f.offset_b = off_proj_tmp;
            ra_f.tag_output = kTagActNeuron;
            ra_f.offset_output = off_hidden;
            ra_f.emit_end_barrier = true;
            ra_f.barrier_msg_id = 0x18;
            emit_residual_add_4core(cmd, ra_f);
        }

        cmd.finalize();
        plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        it = ws.enc_plans.emplace(pkey, std::move(plan)).first;
    }

    auto& plan = it->second;

    // Upload input [S, H] BF16 (reuse Conv1D ION output directly when signature matches!)
    bool reused_conv = false;
    if (g.input_transposed && ws.last_conv_out_ptr == g.input_tensor->data) {
        Cv84x6BufferContext* ibuf = g_buf_reg().find(g.input_tensor->buffer);
        if (ibuf && whisper_buf_signature(ibuf, g.input_tensor) == ws.last_conv_out_sig) {
            auto cit = ws.conv_plans.find(ws.last_conv_plan_key);
            if (cit != ws.conv_plans.end() &&
                cit->second.out_len == g.S && cit->second.out_c_pad == g.hidden_size) {
                const size_t bytes = static_cast<size_t>(g.S) * g.hidden_size * sizeof(uint16_t);
                std::vector<uint16_t> tmp_bf(bytes / 2u);
                cit->second.act_ion.download(tmp_bf.data(), bytes, cit->second.off_out_lc);
                plan.act_ion.upload(tmp_bf.data(), bytes, plan.off_in_lc);
                reused_conv = true;
            }
        }
    }
    if (!reused_conv) {
        std::vector<float> inp_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
        std::vector<uint16_t> in_bf16(static_cast<size_t>(g.S) * g.hidden_size);
        if (g.input_transposed) {
            // Input is [H, S] (ne[0]=S, ne[1]=H) -> transpose to [S, H]
            for (uint32_t c = 0; c < g.hidden_size; ++c) {
                const float* row = inp_f32.data() + static_cast<size_t>(c) * g.S;
                for (uint32_t t = 0; t < g.S; ++t) {
                    in_bf16[static_cast<size_t>(t) * g.hidden_size + c] = f32_to_bf16(row[t]);
                }
            }
        } else {
            f32_to_bf16_vec(inp_f32.data(), in_bf16.data(), in_bf16.size());
        }
        plan.act_ion.upload(in_bf16.data(), in_bf16.size() * sizeof(uint16_t), plan.off_in_lc);
    }

    for (const auto& prog : plan.progs) {
        MultiFullnetRequest req;
        req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({plan.dyn_ion.device_addr(), make_tagged_addr(10u, 0), 0});
        req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
        req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        prog.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }

    const size_t enc_elems = static_cast<size_t>(g.S) * g.hidden_size;
    std::vector<uint16_t> out_bf16(enc_elems);
    plan.act_ion.download(out_bf16.data(), enc_elems * sizeof(uint16_t), plan.off_enc_out);
    std::vector<float> out_f32(enc_elems);
    bf16_to_f32_vec(out_bf16.data(), out_f32.data(), enc_elems);
    store_f32_to_tensor(g.output_tensor, out_f32);

    ws.last_enc_out_ptr = g.output_tensor->data;
    ws.last_enc_out_sig = whisper_vec_signature(out_f32.data(), enc_elems);
    ws.last_enc_plan_key = pkey;

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

// ============================================================================
// Executor 3: Cross-KV Precompute & Persistent ION Pack (1-Launch 1/2/4-core)
// ============================================================================

enum ggml_status execute_matched_cross_kv(Cv84x6BackendContext& ctx,
                                          const MatchedCrossKvGraph& g) {
    if (g.layers.empty() || !g.input_enc || !g.kv_cross_k || !g.kv_cross_v) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = g.layers[0].k_w->buffer;
    Cv84x6BufferContext* wbuf = g_buf_reg().find(w_ggml_buf);
    if (!wbuf) return GGML_STATUS_FAILED;
    for (const auto& ly : g.layers) {
        if (ly.k_w->buffer != w_ggml_buf || ly.v_w->buffer != w_ggml_buf) {
            return GGML_STATUS_FAILED;
        }
        if (ly.k_b && ly.k_b->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
        if (ly.v_b && ly.v_b->buffer != w_ggml_buf) return GGML_STATUS_FAILED;
    }

    // Infer head_dim from k_scale = head_dim^(-0.25) (standard 64 when k_scale == 0.35355339)
    uint32_t head_dim = 64u;
    const float ks = g.layers[0].k_scale;
    if (ks > 0.05f && ks < 0.99f) {
        const long cand = std::lround(std::pow(static_cast<double>(ks), -4.0));
        if (cand >= 16 && (cand % 8) == 0 && (g.hidden_size % static_cast<uint32_t>(cand)) == 0) {
            head_dim = static_cast<uint32_t>(cand);
        }
    }
    if ((g.hidden_size % head_dim) != 0) return GGML_STATUS_FAILED;
    const uint32_t n_heads = g.hidden_size / head_dim;

    auto& ws = get_whisper_state(ctx);

    uint32_t S_pad = 0, B_kv = 0;
    plan_audio_attn_scratch(g.S_enc, head_dim, S_pad, B_kv);
    const uint64_t layer_kv_bytes = align_up_sz(
        static_cast<size_t>(n_heads) * S_pad * head_dim * sizeof(uint16_t), 4096u);
    const uint64_t total_kv_bytes = layer_kv_bytes * g.layers.size();

    // Ensure persistent ION Cross-KV buffers exist and match geometry
    if (!ws.cross_kv.valid ||
        ws.cross_kv.kv_k_tensor != g.kv_cross_k ||
        ws.cross_kv.kv_v_tensor != g.kv_cross_v ||
        ws.cross_kv.n_layers != g.layers.size() ||
        ws.cross_kv.S_enc != g.S_enc ||
        ws.cross_kv.S_pad != S_pad ||
        ws.cross_kv.n_heads != n_heads ||
        ws.cross_kv.head_dim != head_dim) {
        ws.cross_kv.k_ion.release();
        ws.cross_kv.v_ion.release();
        ws.cross_kv.k_ion = rt->alloc_ion(static_cast<size_t>(total_kv_bytes));
        ws.cross_kv.v_ion = rt->alloc_ion(static_cast<size_t>(total_kv_bytes));
        ws.cross_kv.kv_k_tensor = g.kv_cross_k;
        ws.cross_kv.kv_v_tensor = g.kv_cross_v;
        ws.cross_kv.n_layers = static_cast<uint32_t>(g.layers.size());
        ws.cross_kv.S_enc = g.S_enc;
        ws.cross_kv.S_pad = S_pad;
        ws.cross_kv.n_heads = n_heads;
        ws.cross_kv.head_dim = head_dim;
        ws.cross_kv.layer_bytes = layer_kv_bytes;
        ws.cross_kv.valid = true;
    }

    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48) ^
                          (static_cast<uint64_t>(head_dim) << 40);
    auto it = ws.cross_plans.find(pkey);
    if (it == ws.cross_plans.end()) {
        WhisperCrossPlan plan;
        plan.hash = g.structural_hash;
        plan.num_cores = rt->num_cores();
        plan.core_start = rt->core_start();
        plan.S_enc = g.S_enc;
        plan.S_pad = S_pad;
        plan.H = g.hidden_size;
        plan.n_heads = n_heads;
        plan.head_dim = head_dim;
        plan.layer_kv_bytes = layer_kv_bytes;

        std::vector<std::pair<const ggml_tensor*, uint32_t>> wreqs;
        wreqs.reserve(g.layers.size() * 2u);
        for (const auto& ly : g.layers) {
            wreqs.push_back({ly.k_w, 0});
            wreqs.push_back({ly.v_w, 0});
        }
        if (!build_whisper_weight_slab(*rt, w_ggml_buf, wbuf, wreqs, pkey, plan.wslab)) {
            return GGML_STATUS_FAILED;
        }

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
            return off;
        };
        const uint64_t off_enc_in = alloc_bf16(static_cast<uint64_t>(g.S_enc) * g.hidden_size);
        const uint64_t off_k_tmp = alloc_bf16(static_cast<uint64_t>(g.S_enc) * g.hidden_size);
        const uint64_t off_v_tmp = alloc_bf16(static_cast<uint64_t>(g.S_enc) * g.hidden_size);
        plan.off_enc_in = off_enc_in;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto& ly = g.layers[il];
            emit_whisper_linear(cmd, g.S_enc, off_enc_in, kTagActNeuron, off_k_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.k_w), wbuf, ly.k_b);
            emit_whisper_linear(cmd, g.S_enc, off_enc_in, kTagActNeuron, off_v_tmp,
                                find_whisper_mat(plan.wslab, wbuf, ly.v_w), wbuf, ly.v_b);

            CrossKvPackConfig pk;
            pk.S_kv = g.S_enc;
            pk.n_heads = n_heads;
            pk.head_dim = head_dim;
            pk.k_scale = ly.k_scale;
            pk.tag_in = kTagActNeuron;
            pk.offset_k_in = off_k_tmp;
            pk.offset_v_in = off_v_tmp;
            pk.tag_kv_k = kTagWhisperCrossK;
            pk.tag_kv_v = kTagWhisperCrossV;
            pk.offset_kv_k = static_cast<uint64_t>(il) * layer_kv_bytes;
            pk.offset_kv_v = static_cast<uint64_t>(il) * layer_kv_bytes;
            pk.emit_end_barrier = true;
            pk.barrier_msg_id = 0x18;
            emit_cross_kv_pack_4core(cmd, pk);
        }
        cmd.finalize();
        plan.prog = detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion);
        it = ws.cross_plans.emplace(pkey, std::move(plan)).first;
    }

    auto& plan = it->second;

    // Upload encoder features (fast-path direct ION copy when immediately following Encoder)
    bool reused_enc = false;
    if (ws.last_enc_out_ptr == g.input_enc->data) {
        Cv84x6BufferContext* ibuf = g_buf_reg().find(g.input_enc->buffer);
        if (ibuf && whisper_buf_signature(ibuf, g.input_enc) == ws.last_enc_out_sig) {
            auto eit = ws.enc_plans.find(ws.last_enc_plan_key);
            if (eit != ws.enc_plans.end() &&
                eit->second.S == g.S_enc && eit->second.H == g.hidden_size) {
                const size_t bytes = static_cast<size_t>(g.S_enc) * g.hidden_size * sizeof(uint16_t);
                std::vector<uint16_t> tmp_bf(bytes / 2u);
                eit->second.act_ion.download(tmp_bf.data(), bytes, eit->second.off_enc_out);
                plan.act_ion.upload(tmp_bf.data(), bytes, plan.off_enc_in);
                reused_enc = true;
            }
        }
    }
    if (!reused_enc) {
        std::vector<float> enc_f32 = fetch_tensor_as_f32_flat(g.input_enc);
        std::vector<uint16_t> enc_bf16(enc_f32.size());
        f32_to_bf16_vec(enc_f32.data(), enc_bf16.data(), enc_f32.size());
        plan.act_ion.upload(enc_bf16.data(), enc_bf16.size() * sizeof(uint16_t), plan.off_enc_in);
    }

    MultiFullnetRequest req;
    req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({wbuf->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({plan.wslab.ion.device_addr(), make_tagged_addr(kTagWhisperPackW, 0), 0});
    req.outputs.push_back({ws.cross_kv.k_ion.device_addr(), make_tagged_addr(kTagWhisperCrossK, 0), 0});
    req.outputs.push_back({ws.cross_kv.v_ion.device_addr(), make_tagged_addr(kTagWhisperCrossV, 0), 0});
    plan.prog.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

// ============================================================================
// Executor 4: Autoregressive Encoder-Decoder Decoder (1-Launch 1/2/4-core)
// Reuses persistent ION Cross-KV across all Greedy & Beam Search steps!
// ============================================================================

void lookup_whisper_embedding_row_f32(const uint8_t* raw, ggml_type tp,
                                      uint32_t H, int32_t row_id,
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

enum ggml_status execute_matched_encdec_decoder(Cv84x6BackendContext& ctx,
                                                const MatchedEncDecDecoderGraph& g) {
    if (g.layers.empty() || !g.logits_tensor || !g.tok_embd_w || !g.pos_embd_w ||
        !g.tok_ids || !g.pos_ids || !g.kq_mask) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;
    ggml_backend_buffer_t w_ggml_buf = g.layers[0].self_ln_w->buffer;
    Cv84x6BufferContext* wbuf = g_buf_reg().find(w_ggml_buf);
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
        Cv84x6BufferContext* tbuf = g_buf_reg().find(g.tok_embd_w->buffer);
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
        it = ws.dec_progs.emplace(dkey, std::move(entry)).first;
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
    MultiFullnetRequest req;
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
    Cv84x6BufferContext* lbuf = g.logits_tensor->buffer ? g_buf_reg().find(g.logits_tensor->buffer) : nullptr;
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

#endif // CV84X6_ENABLE_BMLIB
