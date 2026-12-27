#include "inferno/weights.hpp"
#include "../src/model/layer_kv.hpp"

#include <cmath>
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
            cache_bounds();
        } else
            interchange(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
