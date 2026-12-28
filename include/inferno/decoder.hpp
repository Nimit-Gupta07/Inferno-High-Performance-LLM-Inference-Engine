#pragma once

#include "inferno/weights.hpp"

#include <functional>
#include <memory>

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
    std::size_t reused_tokens = 0;
    std::size_t prefix_bytes = 0;
    std::size_t prefix_entries = 0;
    bool snapshot_saved = false;
    double lookup_ms = 0;
    double restore_ms = 0;
    double snapshot_ms = 0;
    std::size_t evaluated_tokens = 0;
    std::size_t kv_tokens = 0;
    std::size_t kv_bytes = 0;
    std::size_t kv_capacity_bytes = 0;
};

enum class CacheMode { off, kv };

Generation generate(const Weights& weights, std::span<const int> prompt,
                    int max_new_tokens, const Trace& trace = {}, CacheMode cache = CacheMode::off,
                    int threads = 1, bool simd = false);

namespace detail { class PrefixStore; }

// One immutable model and one trusted request stream per session.
// The caller keeps weights alive and unchanged. Calls are sequential.
class PrefixSession {
    const Weights& weights_;
    std::unique_ptr<detail::PrefixStore> store_;
public:
    static constexpr std::size_t default_budget = 128 * 1024 * 1024;
    explicit PrefixSession(const Weights& weights, std::size_t budget = default_budget);
    PrefixSession(Weights&&, std::size_t = default_budget) = delete;
    ~PrefixSession();
    void clear();
    // The optional diagnostic receives one logit vector per generated ID.
    Generation generate(std::span<const int> prompt, int max_new_tokens,
                        int threads = 1, bool simd = false, const Trace& logits = {});
};
}
