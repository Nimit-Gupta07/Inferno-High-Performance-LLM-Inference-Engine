#include "prefix_score.hpp"

#include <memory>
#include <tuple>

namespace inferno::detail {
Match PrefixStore::find(Tokens prompt, bool simd) {
    auto& index = index_[simd];
    const auto next = index.lower_bound(prompt);
    Match best;
    auto consider = [&](Index::value_type& entry) {
        const auto count = reusable_tokens(prompt, entry.first.ids());
        if (count > best.count)
            best = {&entry.first, &entry.second, count};
    };
    if (next != index.end())
        consider(*next);
    if (next != index.begin() && best.count < prompt.size())
        consider(*std::prev(next));
    return best;
}

// Lower rank leaves first. A logical clock gives stable ties across modes.
bool PrefixStore::precedes(const ClassicUsage& a, const ClassicUsage& b) const {
    switch (policy_) {
    case EvictionPolicy::fifo:
        return a.inserted < b.inserted;
    case EvictionPolicy::lru:
        return std::tie(a.last_use, a.inserted) < std::tie(b.last_use, b.inserted);
    case EvictionPolicy::lfu:
        return std::tie(a.hits, a.last_use, a.inserted) <
               std::tie(b.hits, b.last_use, b.inserted);
    case EvictionPolicy::overlap:
        break; // Requires the resident index to determine the fallback.
    }
    throw std::logic_error("expected a classic eviction policy");
}

void PrefixStore::account(const Index::value_type& entry, bool add) {
    const auto count = entry.first.ids().size();
    const auto kv = count * bytes_per_position;
    const auto tokens = count * sizeof(int);
    const auto logits = entry.first.logits().size_bytes();
    auto update = [add](std::size_t& total, std::size_t amount) {
        if (add)
            total += amount;
        else
            total -= amount;
    };
    update(stats_.kv_bytes, kv);
    update(stats_.token_bytes, tokens);
    update(stats_.logit_bytes, logits);
    update(stats_.metadata_bytes, entry.second.bytes - kv - tokens - logits);
    stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.bytes());
}

void PrefixStore::evict_one() {
    // Only scan when under pressure. Both execution modes share one cap.
    Index* owner = nullptr;
    Index::iterator victim;
    std::optional<scoring::Score> lowest;
    for (std::size_t mode = 0; mode < index_.size(); ++mode) {
        auto& index = index_[mode];
        for (auto it = index.begin(); it != index.end(); ++it) {
            if (policy_ == EvictionPolicy::overlap) {
                // A removal can change both neighbors' fallback lengths.
                const auto score = scoring::score_entry(index, it, *costs_[mode],
                                                         it->second.demand, clock_);
                if (lowest && !score.evict_before(*lowest))
                    continue;
                lowest = score;
            } else if (owner && !precedes(it->second.classic, victim->second.classic)) {
                continue;
            }
            owner = &index;
            victim = it;
        }
    }
    if (!owner)
        throw std::logic_error("inconsistent prefix byte accounting");
    ++stats_.evictions;
    stats_.evicted_bytes += victim->second.bytes;
    account(*victim, false);
    owner->erase(victim);
}

void PrefixStore::finish(const Match& match, std::size_t prompt_size, bool simd,
                         std::optional<Snapshot>& pending, Generation& result) {
    // Stage the node before changing the cache. Its allocator matches the
    // destination, so insertion after eviction needs no further allocation.
    std::optional<Index::node_type> node;
    if (pending) {
        Index staging(&nodes_);
        const auto before = nodes_.live();
        auto it = staging.emplace(std::move(*pending), Usage{}).first;
        it->second.bytes = nodes_.live() - before + it->first.allocated_bytes();
        node.emplace(staging.extract(it));
    }

    const bool overlap = policy_ == EvictionPolicy::overlap;
    if (overlap) {
        // Every index starts empty, so its first access is a full miss.
        // Freeze that scale until clear(). Untimed stores use a common unit.
        if (!costs_[simd]) {
            const double ms = result.prefill_ms - result.lookup_ms;
            costs_[simd] = ms > 0 ? scoring::PrefillCost::smollm2(prompt_size, ms)
                                  : scoring::PrefillCost::smollm2(1, 1);
        }
        ++clock_;
    }
    stats_.prompt_tokens += prompt_size;
    stats_.reused_tokens += match.count;
    if (match.usage) {
        ++stats_.hits;
        if (overlap) {
            match.usage->demand.record_hit(clock_);
        } else {
            ++match.usage->classic.hits;
            match.usage->classic.last_use = ++clock_;
        }
        if (match.count == prompt_size)
            ++stats_.exact_hits;
    } else {
        ++stats_.misses;
    }

    // Generation and callbacks are finished. No reader still borrows the
    // matched snapshot, so it can safely compete with all other entries.
    if (match.count != prompt_size) {
        if (!node || node->mapped().bytes > stats_.budget) {
            ++stats_.skipped;
        } else {
            const auto bytes = node->mapped().bytes;
            while (bytes > stats_.budget - stats_.bytes()) {
                evict_one();
                ++result.evictions;
            }
            if (overlap) {
                std::construct_at(&node->mapped().demand, clock_);
            } else {
                const auto now = ++clock_;
                node->mapped().classic = {now, now, 0};
            }
            const auto inserted = index_[simd].insert(std::move(*node));
            if (!inserted.inserted)
                throw std::logic_error("duplicate snapshot admission");
            account(*inserted.position, true);
            result.snapshot_saved = true;
        }
    }
    result.prefix_stats = stats_;
    result.prefix_entries = index_[0].size() + index_[1].size();
    result.prefix_bytes = stats_.bytes();
}

void PrefixStore::clear() {
    for (auto& index : index_)
        index.clear();
    clock_ = 0;
    costs_ = {};
    const auto budget = stats_.budget;
    stats_ = {};
    stats_.budget = budget;
}
}
