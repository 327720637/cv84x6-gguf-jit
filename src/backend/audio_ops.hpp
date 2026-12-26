#pragma once

#include "ggml-backend.h"

namespace cv84x6::backend {

// Check whether an op is handled by the audio.cpp extension / single-backend
// compatibility layer. Returns true when handled (setting out_supported), or
// false to defer to the core capabilities switch.
bool try_supports_audio_op(const ggml_tensor* op, bool& out_supported);

// Execute an audio.cpp extension or audio-frontend fallback op on the host.
// Returns true when handled (setting out_status), or false to defer to the
// core fallback switch.
bool try_execute_audio_single_op_fallback(const ggml_tensor* node, ggml_status& out_status);

} // namespace cv84x6::backend
