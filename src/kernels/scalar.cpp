#include "inferno/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace inferno {
float dot(Input a, Input b) {
    if (a.empty() || a.size() != b.size())
        throw std::invalid_argument("dot: incompatible vectors");
    // Use a wider accumulator for reductions across long projection rows.
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        sum += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(sum);
}

void matvec(Input weights, Input x, Output y) {
    if (x.empty() || y.empty() || weights.size() % x.size() ||
        weights.size() / x.size() != y.size())
        throw std::invalid_argument("matvec: incompatible dimensions");
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] = dot(weights.subspan(i * x.size(), x.size()), x);
}

void rmsnorm(Input x, Input scale, float epsilon, Output y) {
    if (x.empty() || x.size() != scale.size() || x.size() != y.size() ||
        !(epsilon > 0) || !std::isfinite(epsilon))
        throw std::invalid_argument("rmsnorm: invalid dimensions or epsilon");
    const float factor = 1.0f / std::sqrt(dot(x, x) / x.size() + epsilon);
    for (std::size_t i = 0; i < x.size(); ++i)
        y[i] = x[i] * factor * scale[i];
}

void softmax(Output values) {
    if (values.empty())
        throw std::invalid_argument("softmax: empty input");
    const float peak = *std::max_element(values.begin(), values.end());
    if (!std::isfinite(peak))
        throw std::invalid_argument("softmax: no finite maximum");
    float sum = 0;
    for (auto& v : values) {
        v = std::exp(v - peak);
        sum += v;
    }
    if (!std::isfinite(sum))
        throw std::invalid_argument("softmax: invalid input");
    for (auto& v : values)
        v /= sum;
}
}
