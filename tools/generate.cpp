#include "inferno/decoder.hpp"
#include <nlohmann/json.hpp>

#include <charconv>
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

inferno::EvictionPolicy parse_policy(std::string_view name) {
    if (name == "fifo") return inferno::EvictionPolicy::fifo;
    if (name == "lru") return inferno::EvictionPolicy::lru;
    if (name == "lfu") return inferno::EvictionPolicy::lfu;
    if (name == "overlap") return inferno::EvictionPolicy::overlap;
    throw std::invalid_argument("expected fifo, lru, lfu or overlap");
}

Json handle(const inferno::Weights& weights, inferno::PrefixSession& session, std::string_view policy,
            const Json& request, const inferno::Trace& trace) {
    if (!trace && request.is_object() && request.size() == 1 &&
        request.contains("clear_prefix") && request.at("clear_prefix") == true) {
        session.clear();
        return {{"prefix_entries", 0}, {"prefix_bytes", 0}};
    }
    if (request.contains("prefix_policy") || request.contains("prefix_bytes"))
        throw std::invalid_argument("set --prefix-policy and --prefix-bytes at process startup");
    if (request.contains("clear_prefix"))
        throw std::invalid_argument("clear_prefix requires a separate control request");
    if (!request.is_object() || !request.contains("input_ids") ||
        !request.contains("max_new_tokens"))
        throw std::invalid_argument("expected input_ids and max_new_tokens");
    if (request.value("sampling", "greedy") != "greedy")
        throw std::invalid_argument("only greedy sampling is supported");
    const auto cache = request.value("cache", "off");
    if (cache != "off" && cache != "kv" && cache != "prefix")
        throw std::invalid_argument("cache must be off, kv or prefix");
    if (cache == "prefix" && trace)
        throw std::invalid_argument("full prompt traces require off or kv mode");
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
    const auto result = cache == "prefix"
        ? session.generate(ids, limit, threads, simd)
        : inferno::generate(weights, ids, limit, trace, mode, threads, simd);
    Json response = {{"generated_ids", result.generated_ids}, {"stop_reason", result.eos ? "eos" : "limit"},
            {"precision", weights.quantized() ? "int8" : "fp32"}, {"weight_bytes", weights.bytes()},
            {"prompt_tokens", ids.size()}, {"reused_tokens", result.reused_tokens},
            {"cache", cache}, {"evaluated_tokens", result.evaluated_tokens},
            {"simd", simd}, {"avx2_available", inferno::avx2_available()},
            {"threads", threads}, {"max_threads", inferno::max_threads()},
            {"kv_tokens", result.kv_tokens}, {"kv_bytes", result.kv_bytes},
            {"kv_capacity_bytes", result.kv_capacity_bytes},
            {"prefill_ms", result.prefill_ms}, {"ttft_ms", result.ttft_ms},
            {"decode_ms", result.decode_ms}};
    if (cache == "prefix") {
        const auto& stats = result.prefix_stats;
        response["prefix_policy"] = policy;
        response["evictions"] = result.evictions;
        response["admission_ms"] = result.admission_ms;
        response["prefix_stats"] = {
            {"budget_bytes", stats.budget}, {"peak_bytes", stats.peak_bytes},
            {"kv_bytes", stats.kv_bytes}, {"token_bytes", stats.token_bytes},
            {"logit_bytes", stats.logit_bytes}, {"metadata_bytes", stats.metadata_bytes},
            {"hits", stats.hits}, {"exact_hits", stats.exact_hits}, {"misses", stats.misses},
            {"prompt_tokens", stats.prompt_tokens}, {"reused_tokens", stats.reused_tokens},
            {"evictions", stats.evictions}, {"evicted_bytes", stats.evicted_bytes},
            {"skipped", stats.skipped}
        };
        response["prefix_entries"] = result.prefix_entries;
        response["prefix_bytes"] = result.prefix_bytes;
        response["snapshot_saved"] = result.snapshot_saved;
        response["lookup_ms"] = result.lookup_ms;
        response["restore_ms"] = result.restore_ms;
        response["snapshot_ms"] = result.snapshot_ms;
    }
    return response;
}
}

int main(int argc, char** argv) {
    const bool tracing = argc == 4 && std::string_view(argv[2]) == "--trace";
    if (argc < 2 || argc % 2 != 0) {
        std::cerr << "usage: inferno_generate WEIGHTS_DIR [--trace FILE | "
                     "[--prefix-bytes N] [--prefix-policy fifo|lru|lfu|overlap]]\n";
        return 2;
    }
    try {
        std::size_t budget = inferno::PrefixSession::default_budget;
        std::string_view policy = "lru";
        bool has_budget = false, has_policy = false;
        for (int i = 2; !tracing && i < argc; i += 2) {
            const std::string_view option(argv[i]), value(argv[i + 1]);
            if (option == "--prefix-policy" && !has_policy) {
                policy = value;
                has_policy = true;
            } else if (option == "--prefix-bytes" && !has_budget) {
                has_budget = true;
                const auto end = value.data() + value.size();
                const auto parsed = std::from_chars(value.data(), end, budget);
                if (parsed.ec != std::errc{} || parsed.ptr != end)
                    throw std::invalid_argument("expected nonnegative prefix byte budget");
            } else {
                throw std::invalid_argument("unknown or duplicate option: " + std::string(option));
            }
        }
        const auto eviction = parse_policy(policy);
        const inferno::Weights weights(argv[1]);
        if (weights.profile() != "smollm2-135m-instruct")
            throw std::invalid_argument("expected SmolLM2 weights");
        inferno::PrefixSession session(weights, budget, eviction);
        inferno::Trace trace;
        std::ofstream output;
        if (tracing) {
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
                response = handle(weights, session, policy, Json::parse(line), trace);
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
