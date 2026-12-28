#pragma once

#include <cstddef>
#include <span>
#include <cstdint>

namespace inferno {
using Input = std::span<const float>;
using Output = std::span<float>;

float dot(Input a, Input b);
int max_threads();
void matvec(Input weights, Input x, Output y, int threads = 1);
void matvec_int8(std::span<const std::int8_t> codes, Input scales, Input x, Output y,
                 int threads = 1);
void rmsnorm(Input x, Input scale, float epsilon, Output y);
void softmax(Output values);
}
