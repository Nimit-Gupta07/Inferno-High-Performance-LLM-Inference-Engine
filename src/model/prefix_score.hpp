#pragma once

#include "prefix.hpp"

#include <tuple>

namespace inferno::detail::scoring {
using Tick = std::uint64_t;

// Coefficients are milliseconds, specific to a model and execution configuration.
class PrefillCost {
    double token_, pair_, head_, restore_;
public:
    PrefillCost(double token_ms, double pair_ms, double head_ms, double restore_ms_per_token);
    static PrefillCost smollm2(std::size_t reference_tokens, double reference_prefill_ms,
                               double restore_ms_per_token = 0);

    // Cost of losing an exact snapshot with a fallback of 'overlap' positions.
    double marginal_ms(std::size_t length, std::size_t overlap) const;
};

// Request ticks advance once per successful prefix request, independently
// of the M5.3 clock, which may advance twice for a partial hit and insertion.
class Demand {
    Tick inserted_, last_;
    double mass_ = 1;
public:
    static constexpr double half_life = 64;
    explicit Demand(Tick admitted) : inserted_(admitted), last_(admitted) {}
    double at(Tick now) const;
    void record_hit(Tick now);
    Tick inserted() const { return inserted_; }
    Tick last_use() const { return last_; }
};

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
