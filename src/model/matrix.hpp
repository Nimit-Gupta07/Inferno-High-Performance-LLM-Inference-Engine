#pragma once

#include "inferno/weights.hpp"

#include <algorithm>
#include <stdexcept>
#include <variant>

namespace inferno::detail {
// Borrow a projection once per layer, outside the token loop.
class Matrix {
    std::variant<Tensor, QuantizedTensor> view_;
public:
    Matrix(const Weights& weights, std::string_view name) {
        if (weights.quantized())
            view_ = weights.quantized_at(name);
        else
            view_ = weights.at(name);
    }

    std::size_t rows() const {
        return std::visit([](const auto& w) { return w.rows; }, view_);
    }

    std::size_t cols() const {
        return std::visit([](const auto& w) { return w.cols; }, view_);
    }

    void copy_row(std::size_t id, Output out) const {
        if (id >= rows())
            throw std::out_of_range("token ID outside vocabulary");
        if (out.size() != cols())
            throw std::invalid_argument("incorrect embedding width");
        if (const auto* q = std::get_if<QuantizedTensor>(&view_)) {
            const auto row = q->codes.subspan(id * q->cols, q->cols);
            for (std::size_t j = 0; j < row.size(); ++j)
                out[j] = row[j] * q->scales[id];
        } else {
            const auto row = std::get<Tensor>(view_).data.subspan(id * cols(), cols());
            std::copy(row.begin(), row.end(), out.begin());
        }
    }

    friend void matvec(const Matrix& matrix, Input x, Output y, int threads, bool simd) {
        if (const auto* q = std::get_if<QuantizedTensor>(&matrix.view_))
            matvec_int8(q->codes, q->scales, x, y, threads, simd);
        else
            inferno::matvec(std::get<Tensor>(matrix.view_).data, x, y, threads, simd);
    }
};
}
