#pragma once

#include "prefix.hpp"

#include <tuple>

namespace inferno::detail::scoring {
struct Score {
    std::size_t overlap;
    double marginal_ms;
    double demand;
    double ms_per_byte;
    Tick last_use;
    Tick inserted;

    bool evict_before(const Score& other) const {
        return std::tie(ms_per_byte, last_use, inserted) <
               std::tie(other.ms_per_byte, other.last_use, other.inserted);
    }
};

Score retention(const PrefillCost& cost, std::size_t length, std::size_t overlap,
                std::size_t bytes, const Demand& demand, Tick now);

// Pass one compatible token-ordered index. The closest key on each side
// dominates all farther keys on that side. Never include the candidate itself.
// Read neighbors afresh so removals immediately change the fallback.
template<class Index>
Score score_entry(const Index& index, typename Index::const_iterator it,
                  const PrefillCost& cost, const Demand& demand, Tick now) {
    if (it == index.end())
        throw std::invalid_argument("expected a resident prefix");
    const Tokens ids = ByTokens::key(it->first);
    std::size_t overlap = 0;
    if (it != index.begin())
        overlap = reusable_tokens(ids, ByTokens::key(std::prev(it)->first));
    const auto next = std::next(it);
    if (next != index.end())
        overlap = std::max(overlap, reusable_tokens(ids, ByTokens::key(next->first)));
    return retention(cost, ids.size(), overlap, it->second.bytes, demand, now);
}
}
