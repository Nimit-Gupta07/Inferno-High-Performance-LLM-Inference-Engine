#pragma once

#include "inferno/weights.hpp"

namespace inferno {
// One row of 576 FP32 values per token, starting at absolute position zero.
std::vector<float> embed_tokens(const Weights& weights, std::span<const int> ids);

// Replace each row with the output of one zero-based SmolLM2 decoder layer.
// Attention uses only the current prefix. No state survives the call.
void decoder_block(const Weights& weights, std::size_t layer, Output hidden, int threads = 1, bool simd = false);
}
