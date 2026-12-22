#pragma once

#include "context.hpp"

namespace cv84x6::backend {

// Shared token/hidden staging for the draft and multi-domain assistant.
// The backbone embedding width may differ from the draft's hidden width.
struct MtpInputs {
    bool outids_identity = false;
    GgmlType embd_gt{};
    bool use_fused_e_get_rows = false;
    const int32_t* tok_ids_ptr = nullptr;

    bool prepare_output_ids(BackendContext& ctx, const MatchedMtpGraph& m);
    bool prepare_rows(BackendContext& ctx, const MatchedMtpGraph& m, uint32_t width);
};

} // namespace cv84x6::backend
