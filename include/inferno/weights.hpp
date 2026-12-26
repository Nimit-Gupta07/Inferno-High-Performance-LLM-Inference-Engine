#pragma once

#include "inferno/scalar.hpp"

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

class Weights {
    struct Entry {
        std::size_t rows, cols, start;
    };
    std::map<std::string, Entry, std::less<>> entries_;
    std::vector<float> values_;
    std::string profile_;
public:
    explicit Weights(const std::filesystem::path& directory);
    Tensor at(std::string_view name) const;
    std::size_t size() const { return entries_.size(); }
    std::size_t bytes() const { return values_.size() * sizeof(float); }
    std::string_view profile() const { return profile_; }
};
}
