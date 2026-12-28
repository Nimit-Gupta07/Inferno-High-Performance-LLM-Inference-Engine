#include "inferno/decoder.hpp"
#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using Json = nlohmann::json;

int integer(const Json& value, int minimum, int maximum) {
    if (!value.is_number_integer() || value < minimum || value > maximum)
        throw std::invalid_argument("expected an integer in [" + std::to_string(minimum)
                                    + ", " + std::to_string(maximum) + "]");
    return value.get<int>();
}

Json handle(const inferno::Weights& weights, const Json& request, const inferno::Trace& trace) {
    if (!request.is_object() || !request.contains("input_ids") ||
        !request.contains("max_new_tokens"))
        throw std::invalid_argument("expected input_ids and max_new_tokens");
    if (request.value("sampling", "greedy") != "greedy")
        throw std::invalid_argument("only greedy sampling is supported");
    const auto cache = request.value("cache", "off");
    if (cache != "off" && cache != "kv")
        throw std::invalid_argument("cache must be off or kv");
    const auto& input = request.at("input_ids");
    if (!input.is_array() || input.empty() || input.size() > 8192)
        throw std::invalid_argument("expected a nonempty input_ids array within context");
    const int limit = integer(request.at("max_new_tokens"), 1, 8192);
    const int threads = request.contains("threads")
        ? integer(request.at("threads"), 1, inferno::max_threads()) : 1;
    std::vector<int> ids;
    for (const auto& id : input)
        ids.push_back(integer(id, 0, 49151));
    const auto mode = cache == "kv" ? inferno::CacheMode::kv : inferno::CacheMode::off;
    const bool simd = request.value("simd", false) && inferno::avx2_available();
    const auto result = inferno::generate(weights, ids, limit, trace, mode, threads, simd);
    return {{"generated_ids", result.generated_ids}, {"stop_reason", result.eos ? "eos" : "limit"},
            {"precision", weights.quantized() ? "int8" : "fp32"}, {"weight_bytes", weights.bytes()},
            {"prompt_tokens", ids.size()}, {"reused_tokens", 0},
            {"cache", cache}, {"evaluated_tokens", result.evaluated_tokens},
            {"simd", simd}, {"avx2_available", inferno::avx2_available()},
            {"threads", threads}, {"max_threads", inferno::max_threads()},
            {"kv_tokens", result.kv_tokens}, {"kv_bytes", result.kv_bytes},
            {"kv_capacity_bytes", result.kv_capacity_bytes},
            {"prefill_ms", result.prefill_ms}, {"ttft_ms", result.ttft_ms},
            {"decode_ms", result.decode_ms}};
}
}

int main(int argc, char** argv) {
    if (argc != 2 && !(argc == 4 && std::string_view(argv[2]) == "--trace")) {
        std::cerr << "usage: inferno_generate WEIGHTS_DIR [--trace FILE]\n";
        return 2;
    }
    try {
        const inferno::Weights weights(argv[1]);
        if (weights.profile() != "smollm2-135m-instruct")
            throw std::invalid_argument("expected SmolLM2 weights");
        inferno::Trace trace;
        std::ofstream output;
        if (argc == 4) {
            if (std::filesystem::exists(argv[3]))
                throw std::invalid_argument("trace file already exists");
            output.exceptions(std::ios::failbit | std::ios::badbit);
            output.open(argv[3], std::ios::binary);
            trace = [&](inferno::Input data) {
                output.write(reinterpret_cast<const char*>(data.data()), data.size_bytes());
            };
        }
        std::string line;
        while (std::getline(std::cin, line)) {
            Json response;
            try {
                response = handle(weights, Json::parse(line), trace);
            } catch (const std::exception& e) {
                response = {{"error", e.what()}};
            }
            std::cout << response.dump() << std::endl;
            if (trace) {
                output.close();
                break;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
