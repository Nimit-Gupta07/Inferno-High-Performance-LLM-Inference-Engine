#include "inferno/decoder.hpp"
#include "inferno/block.hpp"
#include "layer_kv.hpp"
#include "matrix.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace inferno {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int eos_id = 2;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::vector<float> evaluate(const Weights& weights, std::span<const int> ids,
                            const Trace& prompt_states, std::span<detail::LayerKV> cache,
                            int threads, bool simd) {
    auto hidden = embed_tokens(weights, ids);
    for (std::size_t layer = 0; layer < detail::layers; ++layer) {
        if (cache.empty())
            decoder_block(weights, layer, hidden, threads, simd);
        else
            detail::append_block(weights, layer, hidden, cache[layer], threads, simd);
        if (prompt_states)
            prompt_states(hidden);
    }

    const auto norm = weights.at("model.norm.weight").data;
    const detail::Matrix table(weights, "model.embed_tokens.weight");
    // Only the final row predicts the next token. Diagnostics also need
    // normalized prompt rows for comparison with the Python reference.
    for (std::size_t i = prompt_states ? 0 : ids.size() - 1; i < ids.size(); ++i) {
        auto row = Output(hidden).subspan(i * table.cols(), table.cols());
        rmsnorm(row, norm, 1e-5f, row);
    }
    if (prompt_states)
        prompt_states(hidden);
    std::vector<float> logits(table.rows());
    matvec(table, Input(hidden).last(table.cols()), logits, threads, simd);
    return logits;
}
}

std::vector<float> forward(const Weights& weights, std::span<const int> ids,
                           const Trace& prompt_states) {
    return evaluate(weights, ids, prompt_states, {}, 1, false);
}

Generation generate(const Weights& weights, std::span<const int> prompt,
                    int max_new_tokens, const Trace& trace, CacheMode cache, int threads, bool simd) {
    const auto start = Clock::now();
    if (prompt.empty() || max_new_tokens <= 0 || prompt.size() > detail::max_positions ||
        static_cast<std::size_t>(max_new_tokens) > detail::max_positions - prompt.size())
        throw std::invalid_argument("expected a prompt and positive output limit within 8192 tokens");

    if (threads < 1 || threads > max_threads())
        throw std::invalid_argument("unsupported thread count");
    Generation result;
    std::vector<detail::LayerKV> layers;
    if (cache == CacheMode::kv) {
        const auto capacity = prompt.size() + max_new_tokens - 1;
        layers.reserve(detail::layers);
        for (std::size_t i = 0; i < detail::layers; ++i)
            layers.emplace_back(capacity);
        result.kv_capacity_bytes = capacity * detail::bytes_per_position;
    }
    std::vector<int> prefix(prompt.begin(), prompt.end());
    auto first = start;
    for (int step = 0; step < max_new_tokens; ++step) {
        std::span<const int> input(prefix);
        if (!layers.empty() && step > 0)
            input = input.last(1);
        const auto logits = evaluate(weights, input, step == 0 ? trace : Trace{}, layers, threads, simd);
        result.evaluated_tokens += input.size();
        if (step == 0)
            result.prefill_ms = elapsed_ms(start, Clock::now());
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("non-finite output logits");
        const auto best = std::max_element(logits.begin(), logits.end());
        const int token = static_cast<int>(best - logits.begin());
        result.generated_ids.push_back(token);
        if (step == 0) {
            first = Clock::now();
            result.ttft_ms = elapsed_ms(start, first);
        }
        if (trace)
            trace(logits);
        if (token == eos_id) {
            result.eos = true;
            break;
        }
        prefix.push_back(token);
    }
    if (result.generated_ids.size() > 1)
        result.decode_ms = elapsed_ms(first, Clock::now());
    if (!layers.empty()) {
        result.kv_tokens = layers.front().size();
        result.kv_bytes = result.kv_tokens * detail::bytes_per_position;
    }
    return result;
}
}
