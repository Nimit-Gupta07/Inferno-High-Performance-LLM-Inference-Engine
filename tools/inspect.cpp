#include "inferno/weights.hpp"

#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: inferno_inspect DIRECTORY\n";
        return 2;
    }
    try {
        const inferno::Weights weights(argv[1]);
        std::cout << weights.profile() << " tensors=" << weights.size()
                  << " bytes=" << weights.bytes()
                  << (weights.quantized() ? " format=i8row-f32le" : "") << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
