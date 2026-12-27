#include "inferno/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#ifdef INFERNO_HAS_OPENMP
#include <omp.h>
#endif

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

int max_threads() {
#if defined(INFERNO_HAS_OPENMP) && _OPENMP >= 200805
    static const int limit = std::min(omp_get_num_procs(), omp_get_thread_limit());
    return limit;
#elif defined(INFERNO_HAS_OPENMP)
    return omp_get_num_procs();
#else
    return 1;
#endif
}

void matvec(Input weights, Input x, Output y, int threads) {
    if (x.empty() || y.empty() || weights.size() % x.size() ||
        weights.size() / x.size() != y.size())
        throw std::invalid_argument("matvec: incompatible dimensions");
    if (threads < 1 || threads > max_threads())
        throw std::invalid_argument("matvec: unsupported thread count");
#ifdef INFERNO_HAS_OPENMP
    if (threads > 1 && weights.size() >= 65536 && y.size() >= static_cast<std::size_t>(threads)) {
        const auto rows = static_cast<std::ptrdiff_t>(y.size());
#pragma omp parallel for schedule(static) num_threads(threads)
        for (std::ptrdiff_t i = 0; i < rows; ++i)
            y[i] = dot(weights.subspan(i * x.size(), x.size()), x);
        return;
    }
#endif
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
