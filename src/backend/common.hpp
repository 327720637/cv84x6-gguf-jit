#pragma once

#include "ggml.h"

#include <chrono>
#include <cstdlib>
#include <cstring>

namespace cv84x6::backend {

inline int32_t op_param_i32(const ggml_tensor* t, int idx) {
    return t->op_params[idx];
}

inline float op_param_f32(const ggml_tensor* t, int idx) {
    float v = 0.0f;
    std::memcpy(&v, &t->op_params[idx], sizeof(float));
    return v;
}

inline bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline int env_int(const char* name, int def_val) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def_val;
    return std::atoi(v);
}

#ifdef CV84X6_ENABLE_BMLIB
inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline double us_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}
#endif

} // namespace cv84x6::backend
