#pragma once

#include "layer_kv.hpp"
#include "prefix_cost.hpp"
#include "inferno/decoder.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <map>
#include <memory_resource>
#include <optional>

namespace inferno::detail {
using Tokens = std::span<const int>;
constexpr std::size_t vocabulary = 49152;

// Return the positions the decoder can actually skip, including the endpoint
// only when the stored logits also belong to this prompt.
inline std::size_t reusable_tokens(Tokens prompt, Tokens stored) {
    const auto end = std::mismatch(prompt.begin(), prompt.end(), stored.begin(), stored.end());
    const auto count = static_cast<std::size_t>(end.first - prompt.begin());
    if (count && count == prompt.size() && count < stored.size())
        return count - 1;
    return count;
}

// Owned, read-only prompt data. Each layer occupies [keys, values] without
// unused decode capacity. Slicing at any position is valid by causality.
class Snapshot {
    std::vector<int> ids_;
    std::vector<float> kv_;
    std::vector<float> logits_;

public:
    Snapshot(Tokens ids, std::span<const LayerKV> state, Input logits)
        : ids_(ids.begin(), ids.end()), logits_(logits.begin(), logits.end()) {
        if (ids.empty() || ids.size() > max_positions || state.size() != layers ||
            logits.size() != vocabulary)
            throw std::invalid_argument("invalid snapshot dimensions");
        kv_.reserve(ids.size() * bytes_per_position / sizeof(float));
        for (const auto& layer : state) {
            if (layer.size() != ids.size())
                throw std::invalid_argument("snapshot must end at the prompt boundary");
            for (const auto rows : {layer.keys(), layer.values()})
                kv_.insert(kv_.end(), rows.begin(), rows.end());
        }
    }

    Tokens ids() const { return ids_; }
    Input logits() const { return logits_; }

    std::size_t allocated_bytes() const {
        return ids_.capacity() * sizeof(int) +
               (kv_.capacity() + logits_.capacity()) * sizeof(float);
    }

    void restore(std::span<LayerKV> state, std::size_t count) const {
        if (state.size() != layers || count > ids_.size())
            throw std::invalid_argument("invalid restore dimensions");
        for (const auto& layer : state)
            if (layer.size() != 0 || layer.capacity() < count)
                throw std::invalid_argument("restore requires empty layers with sufficient capacity");

        const auto stride = ids_.size() * kv_width;
        const auto* source = kv_.data();
        for (auto& layer : state) {
            layer.extend(count);
            for (auto rows : {layer.keys(), layer.values()}) {
                std::copy_n(source, rows.size(), rows.begin());
                source += stride;
            }
        }
    }
};

struct ClassicUsage {
    std::uint64_t inserted, last_use, hits;
};

struct Usage {
    // The session policy is immutable. Share the three words of history so
    // all policies retain the same number of snapshots under the same cap.
    union {
        ClassicUsage classic;
        scoring::Demand demand;
    };
    std::size_t bytes = 0;

    Usage() : classic{} {}
};

struct Match {
    const Snapshot* snapshot = nullptr;
    Usage* usage = nullptr;
    std::size_t count = 0;
};

// All keys sharing a prefix are contiguous in lexicographic order. Therefore
// a longest common prefix occurs at lower_bound or its immediate predecessor.
struct ByTokens {
    using is_transparent = void;
    static Tokens key(const Snapshot& entry) { return entry.ids(); }
    static Tokens key(Tokens ids) { return ids; }

    template<class A, class B>
    bool operator()(const A& a, const B& b) const {
        const auto x = key(a), y = key(b);
        return std::lexicographical_compare(x.begin(), x.end(), y.begin(), y.end());
    }
};

// Count the actual allocator request for a map node, including links, padding,
// the snapshot object and eviction metadata, on each standard library.
class NodeMemory final : public std::pmr::memory_resource {
    std::size_t live_ = 0;

    void* do_allocate(std::size_t n, std::size_t alignment) override {
        auto* p = std::pmr::new_delete_resource()->allocate(n, alignment);
        live_ += n;
        return p;
    }
    void do_deallocate(void* p, std::size_t n, std::size_t alignment) override {
        live_ -= n;
        std::pmr::new_delete_resource()->deallocate(p, n, alignment);
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
public:
    std::size_t live() const { return live_; }
};

class PrefixStore {
    using Index = std::pmr::map<Snapshot, Usage, ByTokens>;
    NodeMemory nodes_;
    std::array<Index, 2> index_{Index(&nodes_), Index(&nodes_)};
    EvictionPolicy policy_;
    PrefixStats stats_;
    std::uint64_t clock_ = 0;

    std::array<std::optional<scoring::PrefillCost>, 2> costs_;

    bool precedes(const ClassicUsage& a, const ClassicUsage& b) const;
    void evict_one();
    void account(const Index::value_type& entry, bool add);
public:
    PrefixStore(std::size_t budget, EvictionPolicy policy) : policy_(policy) {
        stats_.budget = budget;
    }
    Match find(Tokens prompt, bool simd);
    bool can_capture(std::size_t tokens) const {
        return tokens * (bytes_per_position + sizeof(int)) + vocabulary * sizeof(float)
               <= stats_.budget;
    }
    void finish(const Match& match, std::size_t prompt_size, bool simd,
                std::optional<Snapshot>& pending, Generation& result);
    PrefixStats stats() const { return stats_; }
    void clear();
};
}
