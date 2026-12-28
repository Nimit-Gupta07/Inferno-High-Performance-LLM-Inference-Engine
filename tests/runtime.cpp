#include "inferno/weights.hpp"
#include "../src/model/layer_kv.hpp"

#include <cmath>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(bool ok, const char* label) {
    if (!ok)
        throw std::runtime_error(label);
}

void near(float actual, float expected) {
    check(std::abs(actual - expected) <= 1e-6f + 1e-5f * std::abs(expected),
          "unexpected numerical result");
}

template<class Error, class F>
void rejects(F operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("bad input accepted");
}

void scalar() {
    using namespace inferno;
    float x[]{3, -4}, scale[]{2, 0.5f}, out[2];
    near(dot(x, scale), 4);
    rmsnorm(x, scale, 0.5f, out);
    near(out[0], 6 / std::sqrt(13.f));
    near(out[1], -2 / std::sqrt(13.f));
    float zero[]{0, 0};
    rmsnorm(zero, scale, 1e-5f, out);
    near(out[0], 0);
    near(out[1], 0);
    const float masked = -std::numeric_limits<float>::infinity();
    float logits[]{10000, 9999, masked};
    softmax(logits);
    near(logits[0], 0.73105858f);
    near(logits[1], 0.26894142f);
    near(logits[2], 0);
    float invalid[]{masked, masked};
    rejects<std::invalid_argument>([&] { softmax(invalid); });
    rejects<std::invalid_argument>([] { softmax({}); });
    rejects<std::invalid_argument>([&] { dot(x, logits); });
    rejects<std::invalid_argument>([&] { rmsnorm(x, scale, 0, out); });
    rejects<std::invalid_argument>([&] { matvec(logits, x, out); });
}

void threaded_matvec() {
    using namespace inferno;
    constexpr std::size_t rows = 193, cols = 577;
    std::vector<float> matrix(rows * cols), x(cols), expected(rows), actual(rows);
    for (std::size_t i = 0; i < matrix.size(); ++i)
        matrix[i] = static_cast<float>(static_cast<int>(i % 101) - 50) / 53;
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = static_cast<float>(i % 17) / 9;
    matvec(matrix, x, expected);
    for (int n = 1; n <= std::min(max_threads(), 4); ++n) {
        std::fill(actual.begin(), actual.end(), 0.f);
        matvec(matrix, x, actual, n);
        check(actual == expected, "parallel row partition changed results");
    }
    rejects<std::invalid_argument>([&] { matvec(matrix, x, actual, 0); });
    rejects<std::invalid_argument>([&] { matvec(matrix, x, actual, max_threads() + 1); });
}

void cache_bounds() {
    using inferno::detail::LayerKV;
    rejects<std::invalid_argument>([] { LayerKV zero(0); });
    rejects<std::invalid_argument>([] { LayerKV large(8193); });
    LayerKV layer(8192);
    check(layer.size() == 0 && layer.capacity() == 8192, "empty layer");
    layer.extend(1);
    layer.keys()[0] = 1;
    layer.values()[0] = 2;
    layer.extend(8191);
    layer.keys().back() = 3;
    layer.values().back() = 4;
    check(layer.keys().size() == 8192 * 192 && layer.keys()[0] == 1 &&
          layer.values()[0] == 2 && layer.keys().back() == 3, "non-overlapping KV");
    rejects<std::out_of_range>([&] { layer.extend(1); });
    check(layer.size() == 8192 && layer.values().back() == 4, "overflow changed KV");
}

void interchange(const char* directory) {
    const inferno::Weights weights(directory);
    if (weights.quantized()) {
        const auto w = weights.quantized_at("matrix");
        check(w.rows == 2 && w.cols == 3 && w.codes.size() == 6 &&
              w.scales.size() == 2 && weights.bytes() == 26, "INT8 layout");
        check(w.codes[0] == -127 && w.codes[1] == 64 && w.codes[2] == 127 &&
              w.codes[3] == 0 && w.codes[4] == 0 && w.codes[5] == 0, "INT8 codes");
        near(w.scales[0], 2.0f);
        near(w.scales[1], 1.0f);
        near(weights.at("input").data[2], 0.5f);
        rejects<std::runtime_error>([&] { weights.at("matrix"); });
        rejects<std::runtime_error>([&] { weights.quantized_at("input"); });
        return;
    }
    rejects<std::runtime_error>([&] { weights.quantized_at("matrix"); });
    const auto w = weights.at("matrix");
    const auto x = weights.at("input");
    check(w.rows == 2 && w.cols == 3 && x.rows == 3 && x.cols == 1, "shape");
    float y[2];
    inferno::matvec(w.data, x.data, y);
    near(y[0], 1.5f);
    near(y[1], -0.5f);
    rejects<std::out_of_range>([&] { weights.at("absent"); });
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            scalar();
            threaded_matvec();
            cache_bounds();
        } else
            interchange(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
