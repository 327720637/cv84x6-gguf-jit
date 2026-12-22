#pragma once

#include "ggml.h"

#include <cstdint>
#include <vector>

namespace cv84x6::backend {

float read_elem_as_f32(const uint8_t* ptr, ggml_type tp, size_t idx);
void write_elem_from_f32(uint8_t* ptr, ggml_type tp, size_t idx, float v);
std::vector<uint8_t> fetch_tensor_bytes(const ggml_tensor* t);
std::vector<float> fetch_tensor_as_f32_flat(const ggml_tensor* t);
std::vector<int64_t> fetch_tensor_i64_flat(const ggml_tensor* t);
void store_f32_to_tensor(const ggml_tensor* t, const std::vector<float>& vals);

} // namespace cv84x6::backend
