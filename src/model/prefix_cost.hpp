#pragma once

#include <cstddef>
#include <cstdint>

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
}
