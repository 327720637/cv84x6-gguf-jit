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
    const int32_t* d2t_ptr = nullptr;

    MtpInputs input{};
    bool single_launch_draft = false;
    std::vector<uint16_t> collected_norm_bf16{};
    bool fused_lm_ran = false;
    double mtp_npu_us_acc = 0;
    MtpNeuronLayout last_nl{};

    bool prepare();
    void execute_chunks();
    CachedMtpPlan build_mtp_plan(uint32_t cur_M, uint32_t kv_bucket, bool fuse_lm_head,
                                 const std::vector<KvWriteRun>& runs);
    void publish_hidden();
    void execute_head();
    void publish_logits();
};

} // namespace cv84x6::backend
