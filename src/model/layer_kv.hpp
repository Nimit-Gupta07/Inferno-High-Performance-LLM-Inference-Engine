#pragma once

#include "inferno/weights.hpp"

#include <memory>
#include <stdexcept>

namespace inferno::detail {
inline constexpr std::size_t max_positions = 8192;
inline constexpr std::size_t layers = 30;
inline constexpr std::size_t kv_width = 3 * 64;
inline constexpr std::size_t bytes_per_position = 2 * layers * kv_width * sizeof(float);

class LayerKV {
    std::unique_ptr<float[]> storage_;
    std::size_t capacity_;
    std::size_t used_ = 0;

public:
    explicit LayerKV(std::size_t capacity) : capacity_(capacity) {
        if (!capacity || capacity > max_positions)
            throw std::invalid_argument("invalid KV capacity");
        storage_ = std::make_unique_for_overwrite<float[]>(2 * capacity * kv_width);
    }

    std::size_t size() const { return used_; }
    std::size_t capacity() const { return capacity_; }
    Output keys() { return {storage_.get(), used_ * kv_width}; }
    Output values() { return {storage_.get() + capacity_ * kv_width, used_ * kv_width}; }

    Input keys() const { return {storage_.get(), used_ * kv_width}; }
    Input values() const { return {storage_.get() + capacity_ * kv_width, used_ * kv_width}; }

    void extend(std::size_t count) {
        if (count > capacity_ - used_)
            throw std::out_of_range("KV capacity exceeded");
        used_ += count;
    }
};

void append_block(const Weights& weights, std::size_t layer, Output hidden, LayerKV& kv, int threads, bool simd);
}
