#include "../src/model/prefix.hpp"

#include <iostream>
#include <stdexcept>

namespace {
using namespace inferno;
using namespace inferno::detail;
using IDs = std::vector<int>;

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

// Exercise the real index, metadata and byte charges without loading a model.
Generation access(PrefixStore& store, IDs ids, bool simd = false) {
    auto match = store.find(ids, simd);
    std::optional<Snapshot> pending;
    if (match.count < ids.size() && store.can_capture(ids.size())) {
        std::vector<LayerKV> state;
        for (std::size_t i = 0; i < layers; ++i) {
            auto& layer = state.emplace_back(ids.size());
            layer.extend(ids.size());
            std::fill(layer.keys().begin(), layer.keys().end(), 0.f);
            std::fill(layer.values().begin(), layer.values().end(), 0.f);
        }
        pending.emplace(ids, state, std::vector<float>(vocabulary));
    }
    Generation result;
    store.finish(match, ids.size(), simd, pending, result);
    const auto& s = result.prefix_stats;
    check(s.bytes() <= s.peak_bytes && s.peak_bytes <= s.budget, "budget exceeded");
    check(s.logit_bytes == result.prefix_entries * vocabulary * sizeof(float), "logit accounting");
    check(s.kv_bytes == s.token_bytes / sizeof(int) * bytes_per_position, "KV accounting");
    check(s.metadata_bytes >= result.prefix_entries * (sizeof(Snapshot) + sizeof(Usage)),
          "missing metadata");
    return result;
}

void verify() {
    const IDs a{1}, b{2}, c{3};
    PrefixStore probe(1024 * 1024, EvictionPolicy::lru);
    const auto one = access(probe, a).prefix_bytes;
    PrefixStore tight(one - 1, EvictionPolicy::lru);
    check(!access(tight, a).snapshot_saved && tight.stats().skipped == 1, "one byte short");

    for (auto policy : {EvictionPolicy::fifo, EvictionPolicy::lru, EvictionPolicy::lfu}) {
        PrefixStore store(2 * one, policy);
        access(store, a);
        access(store, b, true);
        access(store, a);
        check(access(store, c).evictions == 1, "shared SIMD cap");
        const bool fifo = policy == EvictionPolicy::fifo;
        check(store.find(a, false).count == !fifo && store.find(b, true).count == fifo,
              "FIFO ignores hits, LRU and LFU prefer A");
        store.clear();
        check(!store.stats().bytes() && !store.stats().peak_bytes && !store.stats().hits &&
              !store.stats().misses && !store.stats().evictions, "reset");

        access(store, a);
        access(store, a);
        access(store, a);
        access(store, b);
        access(store, b);
        access(store, c);
        check(store.find(a, false).count == (policy == EvictionPolicy::lfu),
              "LFU must protect frequent but older A");

        store.clear();
        access(store, a);
        access(store, b);
        access(store, b);
        access(store, a);
        access(store, c);
        check(store.find(a, false).count == !fifo, "equal frequency uses least recent");

        store.clear();
        access(store, a);
        access(store, b);
        const auto big = access(store, IDs(4, 10));
        check(big.evictions == 2 && big.prefix_entries == 1 &&
              big.prefix_stats.evicted_bytes == 2 * one, "multiple victims");
        const auto skipped = access(store, IDs(12, 10));
        check(!skipped.snapshot_saved && !skipped.evictions &&
              skipped.prefix_bytes == big.prefix_bytes && skipped.prefix_stats.hits == 1,
              "oversized partial hit");
    }
}
}

int main() {
    try {
        verify();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
