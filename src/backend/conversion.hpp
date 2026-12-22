#pragma once

#include <cstddef>
#include <cstdint>

namespace cv84x6::backend {

void f32_to_bf16_range(const float* src, uint16_t* dst, size_t n);
void f32_to_bf16_vec(const float* src, uint16_t* dst, size_t n);
void bf16_to_f32_range(const uint16_t* src, float* dst, size_t n);
void bf16_to_f32_vec(const uint16_t* src, float* dst, size_t n);

} // namespace cv84x6::backend
