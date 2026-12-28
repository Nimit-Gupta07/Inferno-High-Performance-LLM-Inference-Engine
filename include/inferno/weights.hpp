#pragma once

#include "inferno/scalar.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace inferno {
struct Tensor {
    std::size_t rows;
    std::size_t cols;
    Input data;
};

struct QuantizedTensor {
    std::size_t rows, cols;
    std::span<const std::int8_t> codes;
    Input scales;
};

class Weights {
    struct Entry {
        std::size_t rows, cols, start, scale_start;
        bool quantized;
    };
    std::map<std::string, Entry, std::less<>> entries_;
    std::vector<float> values_;
    std::vector<std::int8_t> codes_;
    std::string profile_;
    const Entry& lookup(std::string_view name) const;
public:
    explicit Weights(const std::filesystem::path& directory);
    Tensor at(std::string_view name) const;
    QuantizedTensor quantized_at(std::string_view name) const;
    bool quantized() const { return !codes_.empty(); }
    std::size_t size() const { return entries_.size(); }
    std::size_t bytes() const { return values_.size() * sizeof(float) + codes_.size(); }
    std::string_view profile() const { return profile_; }
};
}
