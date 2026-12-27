#pragma once

#include <cstddef>
#include <span>

namespace inferno {
using Input = std::span<const float>;
using Output = std::span<float>;

float dot(Input a, Input b);
int max_threads();
void matvec(Input weights, Input x, Output y, int threads = 1);
void rmsnorm(Input x, Input scale, float epsilon, Output y);
void softmax(Output values);
}
