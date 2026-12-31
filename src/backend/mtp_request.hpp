#pragma once

#include "mtp_inputs.hpp"
#include "moe/ops.hpp"

namespace cv84x6::backend {

struct MtpRequest {
    BackendContext& ctx;
    const MatchedMtpGraph& m;
    BareRuntime* rt;
    const bool prof;
    const MatchedLlmLayer& l = m.layers[0];
    BufferContext* wbuf0 = nullptr;
    BufferContext* kv_buf = nullptr;
    BufferContext* head_wbuf = nullptr;
    MatchedLlmGraph draft{};
    ResolvedMoeWeights experts{};
    const MoeAuxPack* aux = nullptr;
    bool eh_is_bf16 = false, lm_is_bf16 = false;
    RepackedTensorInfo eh_meta{}, lm_meta{};
    uint64_t eh_w_off = 0, eh_q_off = 0;
    uint64_t lm_w_off = 0, lm_q_off = 0;
    uint32_t max_seq = 0;
    bool mrope_used = false;
    const float* freq_factors_ptr = nullptr;
    bool has_kq_mask = false, has_kv_rows = false;
    uint32_t mask_cols = 0, kv_rows_slices = 1;
    std::vector<int32_t> d2t_host{};
    const int32_t* d2t_ptr = nullptr;

    MtpInputs input{};
    bool single_launch_draft = false;
    std::vector<uint16_t> collected_norm_bf16{};
    bool fused_lm_ran = false;
    double mtp_npu_us_acc = 0;
    MtpNeuronLayout last_nl{};

    bool reduce_attention = false;
    bool reduce_ffn = false;
    DeviceLink* host_link = nullptr;
    ScclInitInfo sccl_info{};
    bool has_sccl = false;
    const std::vector<detail::StaticProgram>* host_parts = nullptr;

    bool prepare_d2t(const ggml_tensor* ids);
    bool prepare();
    uint32_t begin_chunks();
    CachedMtpPlan* stage_chunk(uint32_t c0, uint32_t chunk_cap);
    void finish_chunk(uint32_t c0, const CachedMtpPlan& plan);
    void execute_chunks(MtpRequest* peer = nullptr, MultiDeviceGroup* group = nullptr);
    CachedMtpPlan build_mtp_plan(uint32_t cur_M, uint32_t kv_bucket, bool fuse_lm_head,
                                 const std::vector<KvWriteRun>& runs,
                                 uint16_t kv_w_sub256 = 0,
                                 std::vector<detail::StaticProgram>* split = nullptr);
    void publish_hidden();
    void execute_head();
    void publish_logits(MultiDeviceGroup* group = nullptr, uint32_t vocab_rank = 0);
};

} // namespace cv84x6::backend
