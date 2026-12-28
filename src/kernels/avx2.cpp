#include "avx2.hpp"

#include <immintrin.h>
#include <type_traits>

namespace inferno::detail {
namespace {
template<class T>
float reduce(const T* row, float scale, Input x) {
    __m256d low = _mm256_setzero_pd(), high = _mm256_setzero_pd();
    std::size_t j = 0;
    for (; j + 8 <= x.size(); j += 8) {
        __m256 w;
        if constexpr (std::is_same_v<T, float>) {
            w = _mm256_loadu_ps(row + j);
        } else {
            // Load exactly eight signed bytes, then reconstruct FP32 weights.
            const auto packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + j));
            w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed)),
                              _mm256_set1_ps(scale));
        }
        const auto a = _mm256_loadu_ps(x.data() + j);
        const auto wl = _mm256_cvtps_pd(_mm256_castps256_ps128(w));
        const auto wh = _mm256_cvtps_pd(_mm256_extractf128_ps(w, 1));
        const auto al = _mm256_cvtps_pd(_mm256_castps256_ps128(a));
        const auto ah = _mm256_cvtps_pd(_mm256_extractf128_ps(a, 1));
        low = _mm256_add_pd(low, _mm256_mul_pd(wl, al));
        high = _mm256_add_pd(high, _mm256_mul_pd(wh, ah));
    }
    const auto four = _mm256_add_pd(low, high);
    const auto two = _mm_add_pd(_mm256_castpd256_pd128(four), _mm256_extractf128_pd(four, 1));
    double sum = _mm_cvtsd_f64(two) + _mm_cvtsd_f64(_mm_unpackhi_pd(two, two));
    for (; j < x.size(); ++j) {
        const float weight = row[j] * scale;
        sum += static_cast<double>(weight) * x[j];
    }
    return static_cast<float>(sum);
}
}

float dot_avx2(Input row, Input x) {
    return reduce(row.data(), 1.f, x);
}

float dot_avx2(std::span<const std::int8_t> row, float scale, Input x) {
    return reduce(row.data(), scale, x);
}
}
