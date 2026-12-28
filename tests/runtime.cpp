#include "inferno/weights.hpp"
#include "../src/model/layer_kv.hpp"
#include "../src/model/prefix.hpp"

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

void int8_matvec() {
    using namespace inferno;
    constexpr std::size_t rows = 193, cols = 577;
    std::vector<std::int8_t> codes(rows * cols);
    std::vector<float> scales(rows), expanded(rows * cols), x(cols), expected(rows), actual(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        scales[i] = (i + 1) / 12345.f;
        for (std::size_t j = 0; j < cols; ++j) {
            const auto idx = i * cols + j;
            codes[idx] = i == 0 ? 0 : static_cast<int>(idx % 255) - 127;
            expanded[idx] = codes[idx] * scales[i];
        }
    }
    for (std::size_t j = 0; j < cols; ++j)
        x[j] = (static_cast<int>(j % 17) - 8) / 9.f;
    matvec(expanded, x, expected);
    for (int n = 1; n <= std::min(max_threads(), 4); ++n) {
        std::fill(actual.begin(), actual.end(), 1.f);
        matvec_int8(codes, scales, x, actual, n);
        check(actual == expected, "INT8 differs from dequantized FP32");
    }
    rejects<std::invalid_argument>([&] { matvec_int8(codes, {}, x, actual); });
    rejects<std::invalid_argument>([&] { matvec_int8({}, scales, x, actual); });
    rejects<std::invalid_argument>([&] { matvec_int8(codes, scales, x, actual, 0); });
}

void simd_matvec() {
    using namespace inferno;
    // Include every tail length, small rows, unaligned starts and parallel work.
    for (std::size_t cols : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 576, 577, 1536}) {
        const std::size_t rows = cols < 16 ? 5 : 193;
        std::vector<float> weights(rows * cols), scales(rows), x(cols), expected(rows), actual(rows);
        std::vector<std::int8_t> codes(rows * cols);
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = (static_cast<int>(i % 113) - 56) / 53.f;
            codes[i] = static_cast<int>(i % 255) - 127;
        }
        for (std::size_t i = 0; i < rows; ++i)
            scales[i] = (i + 1) / 127.f;
        for (std::size_t i = 0; i < cols; ++i)
            x[i] = (static_cast<int>(i % 17) - 8) / 9.f;
        for (int threads : {1, std::min(max_threads(), 4)}) {
            matvec(weights, x, expected);
            matvec(weights, x, actual, threads, true);
            for (std::size_t i = 0; i < rows; ++i)
                near(actual[i], expected[i]);
            matvec_int8(codes, scales, x, expected);
            matvec_int8(codes, scales, x, actual, threads, true);
            for (std::size_t i = 0; i < rows; ++i)
                near(actual[i], expected[i]);
        }
        rejects<std::invalid_argument>([&] { matvec(weights, {}, actual, 1, true); });
        rejects<std::invalid_argument>([&] { matvec_int8(codes, {}, x, actual, 1, true); });
    }
    std::cout << "SIMD request uses " << (avx2_available() ? "AVX2" : "scalar fallback") << '\n';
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

void snapshot_bounds() {
    using namespace inferno::detail;
    std::vector<LayerKV> source, target;
    for (std::size_t i = 0; i < layers; ++i) {
        source.emplace_back(5);
        source.back().extend(3);
        target.emplace_back(2);
        std::fill(source.back().keys().begin(), source.back().keys().end(), float(i + 1));
        std::fill(source.back().values().begin(), source.back().values().end(), -float(i + 1));
    }
    std::vector<int> ids{11, 24, 31};
    std::vector<float> logits(vocabulary, 7.f);
    Snapshot snapshot(ids, source, logits);
    ids[0] = 0;
    logits[0] = 0.f;
    source.clear();
    check(snapshot.ids().front() == 11 && snapshot.logits().front() == 7.f, "snapshot ownership");
    rejects<std::invalid_argument>([&] { snapshot.restore(target, 3); });
    snapshot.restore(target, 2);
    for (std::size_t i = 0; i < layers; ++i)
        check(target[i].size() == 2 && target[i].keys().back() == float(i + 1) &&
              target[i].values().back() == -float(i + 1), "snapshot layer layout");
    rejects<std::invalid_argument>([&] { snapshot.restore(target, 1); });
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
            int8_matvec();
            simd_matvec();
            cache_bounds();
            snapshot_bounds();
        } else
            interchange(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
