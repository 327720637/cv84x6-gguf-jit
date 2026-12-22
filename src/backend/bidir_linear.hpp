#pragma once

#include "buffer.hpp"

namespace cv84x6::backend {

bool emit_bidir_linear(MultiCoreCmdBuffer& cmd, BufferContext* wbuf, uint8_t tag_w,
                       BufferContext* bbuf, uint8_t tag_b, BareRuntime& rt, const ggml_tensor* w,
                       const ggml_tensor* b, uint32_t M, uint8_t tag_in, uint64_t off_in, uint8_t tag_out,
                       uint64_t off_out, uint16_t& msg, bool emit_end_barrier = true);

bool emit_bidir_linear(MultiCoreCmdBuffer& cmd, BufferContext* wbuf0, BareRuntime& rt, const ggml_tensor* w,
                       const ggml_tensor* b, uint32_t M, uint8_t tag_in, uint64_t off_in, uint8_t tag_out,
                       uint64_t off_out, uint8_t tag_w, uint16_t& msg, bool emit_end_barrier = true);

} // namespace cv84x6::backend
