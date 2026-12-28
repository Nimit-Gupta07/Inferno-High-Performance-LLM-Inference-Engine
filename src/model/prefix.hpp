#pragma once

#include "layer_kv.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <set>

namespace inferno::detail {
using Tokens = std::span<const int>;
constexpr std::size_t vocabulary = 49152;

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

struct Match {
    const Snapshot* snapshot = nullptr;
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

class PrefixStore {
    std::array<std::set<Snapshot, ByTokens>, 2> index_;
    const std::size_t budget_;
    std::size_t bytes_ = 0;

    // Logical entry size. Index nodes and allocator overhead are separate.
    static std::size_t charge(std::size_t tokens) {
        return sizeof(Snapshot) + tokens * (bytes_per_position + sizeof(int))
               + vocabulary * sizeof(float);
    }
public:
    explicit PrefixStore(std::size_t budget) : budget_(budget) {}

    Match find(Tokens prompt, bool simd) const {
        const auto& index = index_[simd];
        const auto next = index.lower_bound(prompt);
        Match best;
        auto consider = [&](const Snapshot& entry) {
            const auto ids = entry.ids();
            const auto end = std::mismatch(prompt.begin(), prompt.end(), ids.begin(), ids.end());
            auto count = static_cast<std::size_t>(end.first - prompt.begin());
            // A strict prefix of a saved prompt lacks logits at its endpoint.
            // Re-evaluate its final token instead of using the longer prompt's logits.
            if (count && count == prompt.size() && count < ids.size())
                --count;
            if (count > best.count)
                best = {&entry, count};
        };
        if (next != index.end())
            consider(*next);
        if (next != index.begin() && best.count < prompt.size())
            consider(*std::prev(next));
        return best;
    }

    bool fits(std::size_t tokens) const { return charge(tokens) <= budget_ - bytes_; }

    bool save(Snapshot&& snapshot, bool simd) {
        const auto tokens = snapshot.ids().size();
        if (!fits(tokens) || !index_[simd].insert(std::move(snapshot)).second)
            return false;
        bytes_ += charge(tokens);
        return true;
    }

    std::size_t bytes() const { return bytes_; }
    std::size_t size() const { return index_[0].size() + index_[1].size(); }
    void clear() {
        for (auto& index : index_)
            index.clear();
        bytes_ = 0;
    }
};
}
