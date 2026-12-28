#pragma once

#include "inferno/weights.hpp"

#include <functional>

namespace inferno {
// A diagnostic sink consumes transient FP32 rows synchronously. During
// generation it sees all prompt blocks, final norm, then logits for each step.
using Trace = std::function<void(Input)>;

std::vector<float> forward(const Weights& weights, std::span<const int> ids,
                           const Trace& prompt_states = {});

struct Generation {
    std::vector<int> generated_ids;
    bool eos = false;
    double prefill_ms = 0;
    double ttft_ms = 0;
    double decode_ms = 0;
    std::size_t evaluated_tokens = 0;
    std::size_t kv_tokens = 0;
    std::size_t kv_bytes = 0;
    std::size_t kv_capacity_bytes = 0;
};

enum class CacheMode { off, kv };

Generation generate(const Weights& weights, std::span<const int> prompt,
                    int max_new_tokens, const Trace& trace = {}, CacheMode cache = CacheMode::off,
                    int threads = 1, bool simd = false);
}
