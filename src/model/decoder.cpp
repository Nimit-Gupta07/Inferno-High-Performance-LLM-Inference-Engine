#include "inferno/decoder.hpp"
#include "inferno/block.hpp"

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
}

std::vector<float> forward(const Weights& weights, std::span<const int> ids,
                           const Trace& prompt_states) {
    auto hidden = embed_tokens(weights, ids);
    for (std::size_t layer = 0; layer < 30; ++layer) {
        decoder_block(weights, layer, hidden);
        if (prompt_states)
            prompt_states(hidden);
    }

    const auto norm = weights.at("model.norm.weight").data;
    const auto table = weights.at("model.embed_tokens.weight");
    // Only the final row predicts the next token. Diagnostics also need
    // normalized prompt rows for comparison with the Python reference.
    for (std::size_t i = prompt_states ? 0 : ids.size() - 1; i < ids.size(); ++i) {
        auto row = Output(hidden).subspan(i * table.cols, table.cols);
        rmsnorm(row, norm, 1e-5f, row);
    }
    if (prompt_states)
        prompt_states(hidden);
    std::vector<float> logits(table.rows);
    matvec(table.data, Input(hidden).last(table.cols), logits);
    return logits;
}

Generation generate(const Weights& weights, std::span<const int> prompt,
                    int max_new_tokens, const Trace& trace) {
    const auto start = Clock::now();
    if (prompt.empty() || max_new_tokens <= 0 || prompt.size() > 8192 ||
        static_cast<std::size_t>(max_new_tokens) > 8192 - prompt.size())
        throw std::invalid_argument("expected a prompt and positive output limit within 8192 tokens");

    Generation result;
    std::vector<int> prefix(prompt.begin(), prompt.end());
    auto first = start;
    for (int step = 0; step < max_new_tokens; ++step) {
        const auto logits = forward(weights, prefix, step == 0 ? trace : Trace{});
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
    return result;
}
}
