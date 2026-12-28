#pragma once

#include "layer_kv.hpp"

#include <algorithm>
#include <optional>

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

class PrefixStore {
    std::optional<Snapshot> last_;
    bool simd_ = false;
public:
    Match find(Tokens prompt, bool simd) const {
        if (last_ && simd == simd_ && prompt.size() >= last_->ids().size() &&
            std::equal(last_->ids().begin(), last_->ids().end(), prompt.begin()))
            return {&*last_, last_->ids().size()};
        return {};
    }

    void save(Snapshot&& snapshot, bool simd) {
        last_ = std::move(snapshot);
        simd_ = simd;
    }

    void clear() { last_.reset(); }
};
}
