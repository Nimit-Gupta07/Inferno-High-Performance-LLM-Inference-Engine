#pragma once

#include "inferno/weights.hpp"

#include <cstdint>
#include <functional>
#include <memory>

namespace inferno {
// A diagnostic sink consumes transient FP32 rows synchronously. During
// generation it sees all prompt blocks, final norm, then logits for each step.
using Trace = std::function<void(Input)>;

std::vector<float> forward(const Weights& weights, std::span<const int> ids,
                           const Trace& prompt_states = {});

enum class EvictionPolicy { fifo, lru, lfu, overlap };

// Cumulative until clear(). The four byte categories are disjoint.
struct PrefixStats {
    std::size_t budget = 0, peak_bytes = 0;
    std::size_t kv_bytes = 0, token_bytes = 0, logit_bytes = 0, metadata_bytes = 0;
    std::uint64_t hits = 0, exact_hits = 0, misses = 0;
    std::uint64_t prompt_tokens = 0, reused_tokens = 0;
    std::uint64_t evictions = 0, evicted_bytes = 0, skipped = 0;

    std::size_t bytes() const { return kv_bytes + token_bytes + logit_bytes + metadata_bytes; }
};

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
    std::size_t evictions = 0;
    double admission_ms = 0;
    PrefixStats prefix_stats;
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
    bool busy_ = false;
public:
    static constexpr std::size_t default_budget = 128 * 1024 * 1024;
    explicit PrefixSession(const Weights& weights, std::size_t budget = default_budget,
                           EvictionPolicy policy = EvictionPolicy::lru);
    PrefixSession(Weights&&, std::size_t = default_budget,
                  EvictionPolicy = EvictionPolicy::lru) = delete;
    ~PrefixSession();
    void clear();
    PrefixStats stats() const;
    // The optional diagnostic receives one logit vector per generated ID.
    Generation generate(std::span<const int> prompt, int max_new_tokens,
                        int threads = 1, bool simd = false, const Trace& logits = {});
};
}
