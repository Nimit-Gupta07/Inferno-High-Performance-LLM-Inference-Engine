#include "inferno/decoder.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
using namespace inferno;
using IDs = std::vector<int>;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

void compare(const Weights& weights, PrefixSession& session, const IDs& prompt,
             std::size_t reused, int limit = 3, bool simd = true) {
    const int threads = std::min(4, max_threads());
    std::vector<float> expected, actual;
    int calls = 0;
    const auto control = generate(weights, prompt, limit, [&](Input row) {
        // Original trace includes 30 block states and the normalized prompt.
        if (++calls > 31)
            expected.insert(expected.end(), row.begin(), row.end());
    }, CacheMode::kv, threads, simd);
    const auto result = session.generate(prompt, limit, threads, simd, [&](Input row) {
        actual.insert(actual.end(), row.begin(), row.end());
    });
    check(result.reused_tokens == reused, "unexpected match length");
    check(actual.size() == 49152 * control.generated_ids.size() && actual == expected,
          "step logits differ from KV-only generation");
    check(result.generated_ids == control.generated_ids && result.eos == control.eos,
          "generation mismatch");
    check(result.evaluated_tokens + reused == control.evaluated_tokens, "compute count");
    check(result.kv_bytes == control.kv_bytes && result.kv_capacity_bytes == control.kv_capacity_bytes,
          "active KV accounting");
}

void verify(const Weights& weights) {
    PrefixSession session(weights);
    const IDs a{0, 49151, 49151};
    compare(weights, session, a, 0);
    compare(weights, session, a, 3, 1);
    compare(weights, session, a, 3, 4);
    compare(weights, session, {0, 49151, 49151, 12}, 3);
    compare(weights, session, {501}, 0);
    session.clear();
    compare(weights, session, {501}, 0);
    PrefixSession separate(weights);
    compare(weights, separate, {501}, 0);
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("expected weights directory");
        verify(inferno::Weights(argv[1]));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
