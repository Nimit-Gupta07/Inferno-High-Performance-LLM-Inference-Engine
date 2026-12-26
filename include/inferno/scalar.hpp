#pragma once

#include <cstddef>
#include <span>

namespace inferno {
using Input = std::span<const float>;
using Output = std::span<float>;

float dot(Input a, Input b);
void matvec(Input weights, Input x, Output y);
void rmsnorm(Input x, Input scale, float epsilon, Output y);
void softmax(Output values);
}
