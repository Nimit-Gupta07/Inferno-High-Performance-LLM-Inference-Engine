#pragma once

#include "inferno/scalar.hpp"

namespace inferno::detail {
// Called only after checking host support and validating dimensions.
float dot_avx2(Input row, Input x);
float dot_avx2(std::span<const std::int8_t> row, float scale, Input x);
}
