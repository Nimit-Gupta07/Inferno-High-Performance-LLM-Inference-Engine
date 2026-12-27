#include "inferno/block.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: inferno_block WEIGHTS_DIR < token_ids.txt\n";
        return 2;
    }
    try {
        std::vector<int> ids;
        std::string token;
        while (std::cin >> token) {
            int id;
            const auto end = token.data() + token.size();
            const auto result = std::from_chars(token.data(), end, id);
            if (result.ec != std::errc{} || result.ptr != end)
                throw std::invalid_argument("expected integer token IDs");
            ids.push_back(id);
        }
        const inferno::Weights weights(argv[1]);
        auto hidden = inferno::embed_tokens(weights, ids);
        inferno::decoder_block(weights, 0, hidden);

        // Preserve FP32 values across the text boundary, one row per token.
        const auto width = hidden.size() / ids.size();
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (std::size_t i = 0; i < hidden.size(); ++i)
            std::cout << hidden[i] << ((i + 1) % width ? ' ' : '\n');
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
