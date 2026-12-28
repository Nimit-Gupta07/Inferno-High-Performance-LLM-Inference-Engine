#include "inferno/scalar.hpp"

#ifdef INFERNO_HAS_AVX2
#include "avx2.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#endif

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

bool avx2_available() {
#if defined(INFERNO_HAS_AVX2) && defined(_WIN32)
    static const bool available = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE);
    return available;
#elif defined(INFERNO_HAS_AVX2) && (defined(__GNUC__) || defined(__clang__))
    static const bool available = __builtin_cpu_supports("avx2");
    return available;
#else
    return false;
#endif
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

namespace {
template<class Row>
void project_rows(std::size_t elements, Input x, Output y, int threads, Row compute) {
    if (x.empty() || y.empty() || elements % x.size() ||
        elements / x.size() != y.size())
        throw std::invalid_argument("matvec: incompatible dimensions");
    if (threads < 1 || threads > max_threads())
        throw std::invalid_argument("matvec: unsupported thread count");
#ifdef INFERNO_HAS_OPENMP
    if (threads > 1 && elements >= 65536 && y.size() >= static_cast<std::size_t>(threads)) {
        const auto rows = static_cast<std::ptrdiff_t>(y.size());
#pragma omp parallel for schedule(static) num_threads(threads)
        for (std::ptrdiff_t i = 0; i < rows; ++i)
            y[i] = compute(i);
        return;
    }
#endif
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] = compute(i);
}

}

void matvec(Input weights, Input x, Output y, int threads, [[maybe_unused]] bool simd) {
#ifdef INFERNO_HAS_AVX2
    if (simd && avx2_available()) {
        project_rows(weights.size(), x, y, threads, [&](std::size_t i) {
            return detail::dot_avx2(weights.subspan(i * x.size(), x.size()), x);
        });
        return;
    }
#endif
    project_rows(weights.size(), x, y, threads, [&](std::size_t i) {
        return dot(weights.subspan(i * x.size(), x.size()), x);
    });
}

void matvec_int8(std::span<const std::int8_t> codes, Input scales, Input x, Output y,
                 int threads, [[maybe_unused]] bool simd) {
    if (scales.size() != y.size())
        throw std::invalid_argument("matvec_int8: expected one scale per row");
#ifdef INFERNO_HAS_AVX2
    if (simd && avx2_available()) {
        project_rows(codes.size(), x, y, threads, [&](std::size_t i) {
            return detail::dot_avx2(codes.subspan(i * x.size(), x.size()), scales[i], x);
        });
        return;
    }
#endif
    project_rows(codes.size(), x, y, threads, [&](std::size_t i) {
        const auto row = codes.subspan(i * x.size(), x.size());
        const float scale = scales[i];
        // Match dot() on reconstructed FP32 weights without storing a second matrix.
        double sum = 0;
        for (std::size_t j = 0; j < row.size(); ++j) {
            const float weight = row[j] * scale;
            sum += static_cast<double>(weight) * x[j];
        }
        return static_cast<float>(sum);
    });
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
