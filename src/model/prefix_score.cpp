#include "prefix_score.hpp"

#include <cmath>

namespace inferno::detail::scoring {
namespace {
void validate_length(std::size_t length) {
    if (length == 0 || length > max_positions)
        throw std::invalid_argument("prefix length outside model context");
}
}

PrefillCost::PrefillCost(double token_ms, double pair_ms, double head_ms, double restore_ms_per_token)
    : token_(token_ms), pair_(pair_ms), head_(head_ms), restore_(restore_ms_per_token) {
    for (double value : {token_, pair_, head_, restore_})
        if (!std::isfinite(value) || value < 0)
            throw std::invalid_argument("expected finite nonnegative cost coefficients");
    if (token_ == 0 && pair_ == 0)
        throw std::invalid_argument("missing prefill work");
}

PrefillCost PrefillCost::smollm2(std::size_t reference_tokens, double reference_prefill_ms,
                                  double restore_ms_per_token) {
    validate_length(reference_tokens);
    // Count the seven dense projections per layer, QK and weighted V per
    // causal pair, and a single tied vocabulary projection per prompt.
    constexpr double width = 576, ffn = 1536;
    constexpr double token = layers * width * (2 * width + 2 * kv_width + 3 * ffn);
    constexpr double pair = layers * 2 * width;
    constexpr double head = vocabulary * width;
    const double n = static_cast<double>(reference_tokens);
    const double ms_per_mac = reference_prefill_ms / (token * n + pair * n * (n + 1) / 2 + head);
    return {token * ms_per_mac, pair * ms_per_mac, head * ms_per_mac, restore_ms_per_token};
}

double PrefillCost::marginal_ms(std::size_t length, std::size_t overlap) const {
    validate_length(length);
    if (overlap >= length)
        throw std::invalid_argument("fallback must leave at least one position to evaluate");
    const double suffix = static_cast<double>(length - overlap);
    // T(length) - T(overlap), including suffix attention to the restored rows.
    const double pairs = suffix * (length + overlap + 1) / 2;
    const double saved = suffix * (token_ - restore_) + pairs * pair_ + head_;
    if (!std::isfinite(saved))
        throw std::overflow_error("nonfinite prefill estimate");
    return std::max(0.0, saved);
}

double Demand::at(Tick now) const {
    if (now < last_)
        throw std::invalid_argument("request clock moved backwards");
    return mass_ * std::exp2(-static_cast<double>(now - last_) / half_life);
}

void Demand::record_hit(Tick now) {
    if (now <= last_)
        throw std::invalid_argument("hit must follow the previous request");
    mass_ = at(now) + 1;
    last_ = now;
}

Score retention(const PrefillCost& cost, std::size_t length, std::size_t overlap,
                std::size_t bytes, const Demand& demand, Tick now) {
    if (!bytes)
        throw std::invalid_argument("missing snapshot byte charge");
    const double saved = cost.marginal_ms(length, overlap);
    const double frequency = demand.at(now);
    const double value = (saved / static_cast<double>(bytes)) * frequency;
    if (!std::isfinite(value))
        throw std::overflow_error("nonfinite retention score");
    return {overlap, saved, frequency, value, demand.last_use(), demand.inserted()};
}
}
