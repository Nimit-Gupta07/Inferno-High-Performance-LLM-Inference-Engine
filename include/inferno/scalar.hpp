#pragma once

#include <cstddef>
#include <span>
#include <cstdint>

namespace inferno {
using Input = std::span<const float>;
using Output = std::span<float>;

float dot(Input a, Input b);
int max_threads();
bool avx2_available();
void matvec(Input weights, Input x, Output y, int threads = 1, bool simd = false);
void matvec_int8(std::span<const std::int8_t> codes, Input scales, Input x, Output y,
                 int threads = 1, bool simd = false);
void rmsnorm(Input x, Input scale, float epsilon, Output y);
void softmax(Output values);
}
