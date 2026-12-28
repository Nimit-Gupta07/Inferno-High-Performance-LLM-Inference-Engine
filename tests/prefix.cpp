#include "inferno/decoder.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
using namespace inferno;
using IDs = std::vector<int>;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

Generation compare(const Weights& weights, PrefixSession& session, const IDs& prompt,
             std::size_t reused, int limit = 3, bool simd = true) {
    const int threads = std::min(4, max_threads());
    std::vector<float> expected, actual;
    int calls = 0;
    const auto control = generate(weights, prompt, limit, [&](Input row) {
        // Original trace includes 30 block states and the normalized prompt.
        if (++calls > 31)
            expected.insert(expected.end(), row.begin(), row.end());
    }, CacheMode::kv, threads, simd);
    const auto result = session.generate(prompt, limit, threads, simd, [&](Input row) {
        actual.insert(actual.end(), row.begin(), row.end());
    });
    check(result.reused_tokens == reused, "unexpected match length");
    check(actual.size() == 49152 * control.generated_ids.size() && actual == expected,
          "step logits differ from KV-only generation");
    check(result.generated_ids == control.generated_ids && result.eos == control.eos,
          "generation mismatch");
    check(result.evaluated_tokens + reused == control.evaluated_tokens, "compute count");
    check(result.kv_bytes == control.kv_bytes && result.kv_capacity_bytes == control.kv_capacity_bytes,
          "active KV accounting");
    check(result.prefix_bytes == result.prefix_stats.bytes() &&
          result.prefix_bytes <= result.prefix_stats.peak_bytes &&
          result.prefix_stats.peak_bytes <= result.prefix_stats.budget, "prefix cap");
    return result;
}

void verify(const Weights& weights) {
    PrefixSession session(weights);
    const IDs a{0, 49151, 49151};
    compare(weights, session, a, 0);
    compare(weights, session, a, 3, 1);
    compare(weights, session, a, 3, 4);
    compare(weights, session, {0, 49151, 49151, 12}, 3);
    compare(weights, session, {501}, 0);
    session.clear();
    compare(weights, session, {501}, 0);
    PrefixSession separate(weights);
    compare(weights, separate, {501}, 0);

    session.clear();
    compare(weights, session, {11, 24, 31, 40}, 0);
    compare(weights, session, {11, 24, 31, 52}, 3);
    compare(weights, session, {11, 25, 31, 40}, 1);
    // A better match exists before the most recently inserted key.
    compare(weights, session, {11, 24, 31, 40, 50}, 4);
    compare(weights, session, {11, 24, 31, 39}, 3);
    compare(weights, session, {11, 24, 31, 52}, 4);
    // Shorter prompt needs its own last logit row the first time.
    compare(weights, session, {11, 24, 31}, 2);
    compare(weights, session, {11, 24, 31}, 3);
    compare(weights, session, {11}, 0);
    compare(weights, session, {11}, 1);
    compare(weights, session, {11, 24, 31, 40}, avx2_available() ? 0 : 4, 2, false);
    compare(weights, session, {11, 24, 31, 40}, 4, 2, true);

    const IDs fresh{92, 12};
    bool failed = false;
    try {
        session.generate(fresh, 2, 1, true, [](Input) { throw std::runtime_error("cancel"); });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed, "expected canceled generation");
    compare(weights, session, fresh, 0);

    PrefixSession probe(weights);
    const auto cold = probe.generate(a, 1);
    check(cold.snapshot_saved && cold.prefix_entries == 1 && cold.prefix_bytes > cold.kv_bytes,
          "cold snapshot missing");
    const auto one = cold.prefix_bytes;
    for (auto policy : {EvictionPolicy::fifo, EvictionPolicy::lru, EvictionPolicy::lfu,
                        EvictionPolicy::overlap}) {
        PrefixSession limited(weights, one, policy);
        const auto admitted = compare(weights, limited, a, 0, 1);
        const auto duplicate = compare(weights, limited, a, 3, 1);
        check(admitted.snapshot_saved && !duplicate.snapshot_saved &&
              duplicate.prefix_entries == 1 && duplicate.prefix_bytes == one, "exact byte cap");
        // A larger extension reuses the original and must leave it intact.
        const auto oversized = compare(weights, limited, {0, 49151, 49151, 4}, 3, 1);
        check(!oversized.snapshot_saved && !oversized.evictions &&
              oversized.prefix_stats.skipped == 1, "oversized request displaced data");
        // This snapshot replaces its source after the last decode step.
        const auto partial = compare(weights, limited, {0, 49151, 7}, 2, 2);
        check(partial.snapshot_saved && partial.evictions == 1 &&
              partial.prefix_stats.evicted_bytes == one, "partial eviction");
        compare(weights, limited, {0, 49151, 7}, 3, 2);
        compare(weights, limited, a, 2, 2);
        const auto totals = limited.stats();
        check(totals.hits == 5 && totals.exact_hits == 2 && totals.misses == 1 &&
              totals.evictions == 2 && totals.reused_tokens == 13 && totals.prompt_tokens == 19,
              "session counters");
    }
    PrefixSession guarded(weights, one);
    guarded.generate(a, 1);
    try {
        guarded.generate(a, 1, 1, false, [&](Input) { guarded.clear(); });
        check(false, "cleared active snapshot");
    } catch (const std::logic_error&) {}
    check(guarded.stats().hits == 0 && guarded.stats().misses == 1, "failed request counted");
    check(guarded.generate(a, 1).reused_tokens == 3, "failed callback lost snapshot");

    PrefixSession disabled(weights, 0);
    compare(weights, disabled, a, 0, 1);
    compare(weights, disabled, a, 0, 1);
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("expected weights directory");
        verify(inferno::Weights(argv[1]));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
