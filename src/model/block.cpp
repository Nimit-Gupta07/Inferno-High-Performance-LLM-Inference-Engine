#include "inferno/block.hpp"
#include "layer_kv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace inferno {
namespace {
using detail::max_positions;
using detail::kv_width;
constexpr std::size_t heads = 9, kv_heads = 3, head_size = 64;
constexpr std::size_t width = heads * head_size;
static_assert(kv_width == kv_heads * head_size);
constexpr std::size_t ffn_width = 1536;
constexpr float epsilon = 1e-5f;

void rotate(Output query, Output key, std::size_t position) {
    // Llama pairs coordinate i with i + 32, not the adjacent coordinate.
    constexpr auto half = head_size / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const float frequency = 1.f / std::pow(100000.f, static_cast<float>(i) / half);
        const float angle = static_cast<float>(position) * frequency;
        const float c = std::cos(angle), s = std::sin(angle);
        for (auto row : {query, key}) {
            for (std::size_t j = i; j < row.size(); j += head_size) {
                const float x = row[j], y = row[j + half];
                row[j] = x * c - y * s;
                row[j + half] = x * s + y * c;
            }
        }
    }
}

void attention(Input query, Input keys, Input values, Output scores, Output context) {
    const float scale = 1.f / std::sqrt(static_cast<float>(head_size));
    for (std::size_t h = 0; h < heads; ++h) {
        const auto q = query.subspan(h * head_size, head_size);
        const auto offset = (h / (heads / kv_heads)) * head_size;
        for (std::size_t t = 0; t < scores.size(); ++t) {
            const auto k = keys.subspan(t * kv_width + offset, head_size);
            scores[t] = dot(q, k) * scale;
        }
        softmax(scores);
        auto out = context.subspan(h * head_size, head_size);
        std::fill(out.begin(), out.end(), 0.f);
        for (std::size_t t = 0; t < scores.size(); ++t) {
            const auto v = values.subspan(t * kv_width + offset, head_size);
            for (std::size_t i = 0; i < head_size; ++i)
                out[i] += scores[t] * v[i];
        }
    }
}
}

std::vector<float> embed_tokens(const Weights& weights, std::span<const int> ids) {
    if (ids.empty() || ids.size() > max_positions)
        throw std::invalid_argument("expected 1 to 8192 tokens");
    const auto table = weights.at("model.embed_tokens.weight");
    std::vector<float> hidden(ids.size() * width);
    for (std::size_t pos = 0; pos < ids.size(); ++pos) {
        const auto id = static_cast<std::size_t>(ids[pos]);
        if (id >= table.rows)
            throw std::out_of_range("token ID outside vocabulary");
        const auto row = table.data.subspan(id * width, width);
        std::copy(row.begin(), row.end(), hidden.begin() + pos * width);
    }
    return hidden;
}

void decoder_block(const Weights& weights, std::size_t layer, Output hidden, int threads) {
    detail::LayerKV scratch(hidden.size() / width);
    detail::append_block(weights, layer, hidden, scratch, threads);
}

void detail::append_block(const Weights& weights, std::size_t layer, Output hidden,
                          LayerKV& kv, int threads) {
    if (hidden.empty() || hidden.size() % width || hidden.size() > max_positions * width)
        throw std::invalid_argument("invalid decoder input shape");
    const auto prefix = "model.layers." + std::to_string(layer) + ".";
    const auto weight = [&](const char* name) { return weights.at(prefix + name + ".weight").data; };
    const auto input_norm = weight("input_layernorm");
    const auto wq = weight("self_attn.q_proj");
    const auto wk = weight("self_attn.k_proj");
    const auto wv = weight("self_attn.v_proj");
    const auto wo = weight("self_attn.o_proj");
    const auto post_norm = weight("post_attention_layernorm");
    const auto w_gate = weight("mlp.gate_proj");
    const auto w_up = weight("mlp.up_proj");
    const auto w_down = weight("mlp.down_proj");

    const auto count = hidden.size() / width;
    const auto start = kv.size();
    kv.extend(count);
    auto keys = kv.keys(), values = kv.values();
    std::vector<float> scores(kv.size());
    std::array<float, width> normalized, query, context, projected;
    std::array<float, ffn_width> gate, up;
    for (std::size_t i = 0; i < count; ++i) {
        const auto pos = start + i;
        auto row = hidden.subspan(i * width, width);
        auto key = keys.subspan(pos * kv_width, kv_width);
        auto value = values.subspan(pos * kv_width, kv_width);
        rmsnorm(row, input_norm, epsilon, normalized);
        matvec(wq, normalized, query, threads);
        matvec(wk, normalized, key, threads);
        matvec(wv, normalized, value, threads);
        rotate(query, key, pos);

        // Only positions 0 through pos participate in the softmax.
        attention(query, keys, values, Output(scores).first(pos + 1), context);
        matvec(wo, context, projected, threads);
        for (std::size_t i = 0; i < width; ++i)
            row[i] += projected[i];

        rmsnorm(row, post_norm, epsilon, normalized);
        matvec(w_gate, normalized, gate, threads);
        matvec(w_up, normalized, up, threads);
        for (std::size_t i = 0; i < ffn_width; ++i)
            gate[i] = (gate[i] / (1.f + std::exp(-gate[i]))) * up[i];
        matvec(w_down, gate, projected, threads);
        for (std::size_t i = 0; i < width; ++i)
            row[i] += projected[i];
    }
}
}
