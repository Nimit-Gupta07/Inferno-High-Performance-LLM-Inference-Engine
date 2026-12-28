#include "inferno/decoder.hpp"
#include "inferno/block.hpp"
#include "layer_kv.hpp"
#include "matrix.hpp"
#include "prefix.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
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

namespace {
Generation run(const Weights& weights, std::span<const int> prompt, int max_new_tokens,
               const Trace& trace, CacheMode cache, int threads, bool simd,
               detail::PrefixStore* store) {
    const auto start = Clock::now();
    if (prompt.empty() || max_new_tokens <= 0 || prompt.size() > detail::max_positions ||
        static_cast<std::size_t>(max_new_tokens) > detail::max_positions - prompt.size())
        throw std::invalid_argument("expected a prompt and positive output limit within 8192 tokens");

    if (threads < 1 || threads > max_threads())
        throw std::invalid_argument("unsupported thread count");
    for (int id : prompt)
        if (id < 0 || static_cast<std::size_t>(id) >= detail::vocabulary)
            throw std::out_of_range("token ID outside vocabulary");

    Generation result;
    std::vector<detail::LayerKV> layers;
    if (cache == CacheMode::kv) {
        const auto capacity = prompt.size() + max_new_tokens - 1;
        layers.reserve(detail::layers);
        for (std::size_t i = 0; i < detail::layers; ++i)
            layers.emplace_back(capacity);
        result.kv_capacity_bytes = capacity * detail::bytes_per_position;
    }
    detail::Match match;
    std::optional<detail::Snapshot> pending;
    if (store) {
        const auto lookup = Clock::now();
        match = store->find(prompt, simd);
        const auto restore = Clock::now();
        result.lookup_ms = elapsed_ms(lookup, restore);
        if (match.snapshot) {
            match.snapshot->restore(layers, match.count);
            result.restore_ms = elapsed_ms(restore, Clock::now());
            result.reused_tokens = match.count;
        }
    }
    std::vector<int> prefix(prompt.begin(), prompt.end());
    auto first = start;
    for (int step = 0; step < max_new_tokens; ++step) {
        std::span<const int> input(prefix);
        if (step == 0)
            input = input.subspan(result.reused_tokens);
        else if (!layers.empty())
            input = input.last(1);

        // Exact hits already have the distribution for the first token.
        std::vector<float> computed;
        Input logits;
        if (input.empty()) {
            logits = match.snapshot->logits();
        } else {
            const bool trace_prompt = step == 0 && !store;
            computed = evaluate(weights, input, trace_prompt ? trace : Trace{}, layers, threads, simd);
            logits = computed;
        }
        result.evaluated_tokens += input.size();
        if (step == 0)
            result.prefill_ms = elapsed_ms(start, Clock::now());
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("non-finite output logits");
        if (store && step == 0 && !input.empty() && store->can_capture(prompt.size())) {
            // Capture before feedback appends generated tokens. Publish only on success.
            const auto capture = Clock::now();
            pending.emplace(prompt, layers, logits);
            result.snapshot_ms = elapsed_ms(capture, Clock::now());
        }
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
    if (store) {
        const auto admission = Clock::now();
        store->finish(match, prompt.size(), simd, pending, result);
        result.admission_ms = elapsed_ms(admission, Clock::now());
    }
    return result;
}
}

Generation generate(const Weights& weights, std::span<const int> prompt,
                    int max_new_tokens, const Trace& trace, CacheMode cache, int threads, bool simd) {
    return run(weights, prompt, max_new_tokens, trace, cache, threads, simd, nullptr);
}

PrefixSession::PrefixSession(const Weights& weights, std::size_t budget, EvictionPolicy policy)
    : weights_(weights), store_(std::make_unique<detail::PrefixStore>(budget, policy)) {}

PrefixSession::~PrefixSession() = default;

PrefixStats PrefixSession::stats() const { return store_->stats(); }

void PrefixSession::clear() {
    if (busy_)
        throw std::logic_error("cannot clear an active prefix session");
    store_->clear();
}

Generation PrefixSession::generate(std::span<const int> prompt, int max_new_tokens,
                                   int threads, bool simd, const Trace& logits) {
    // A logit callback must not invalidate a borrowed snapshot or its usage record.
    if (busy_)
        throw std::logic_error("prefix session already active");
    busy_ = true;
    struct Reset {
        bool& busy;
        ~Reset() { busy = false; }
    } reset{busy_};
    return run(weights_, prompt, max_new_tokens, logits, CacheMode::kv, threads,
               simd && avx2_available(), store_.get());
}
}
