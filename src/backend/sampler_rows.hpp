#pragma once

#include "context.hpp"
#include "sampling_prefix.hpp"

namespace cv84x6::backend {

struct HostSamplerRows {
    struct Selected {
        std::vector<int32_t> ids;
        std::vector<float> values;
    };
    detail::SamplingPrefix plan;
    std::vector<Selected> selected;

    // Only read the mapped device result when its owner, generation and
    // shape still match. A deferred output head uses the ordinary reader.
    static const uint16_t* mapped_logits(BackendContext& ctx, const ggml_tensor* logits);
    bool prepare(BackendContext& ctx, ggml_cgraph* graph, int first, const ggml_tensor* logits);
};

} // namespace cv84x6::backend
