#include "inferno/weights.hpp"

#include <bit>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace inferno {
namespace {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little);
constexpr auto revision = "12fd25f77366fa6b3b4b768ec3050bf629380bac";
using Shapes = std::map<std::string, std::pair<std::size_t, std::size_t>>;

Shapes schema(const std::string& profile, const std::string& rev) {
    if (profile == "fixture" && rev == "v1")
        return {{"matrix", {2, 3}}, {"input", {3, 1}}};
    if (profile != "smollm2-135m-instruct" || rev != revision)
        throw std::runtime_error("unsupported model or revision");
    Shapes shapes{{"model.embed_tokens.weight", {49152, 576}},
                  {"model.norm.weight", {576, 1}}};
    for (int i = 0; i < 30; ++i) {
        const auto p = "model.layers." + std::to_string(i) + ".";
        shapes[p + "input_layernorm.weight"] = {576, 1};
        shapes[p + "post_attention_layernorm.weight"] = {576, 1};
        shapes[p + "self_attn.q_proj.weight"] = {576, 576};
        shapes[p + "self_attn.k_proj.weight"] = {192, 576};
        shapes[p + "self_attn.v_proj.weight"] = {192, 576};
        shapes[p + "self_attn.o_proj.weight"] = {576, 576};
        shapes[p + "mlp.gate_proj.weight"] = {1536, 576};
        shapes[p + "mlp.up_proj.weight"] = {1536, 576};
        shapes[p + "mlp.down_proj.weight"] = {576, 1536};
    }
    return shapes;
}

template<class... Fields>
void parse(const std::string& line, Fields&... fields) {
    std::istringstream stream(line);
    std::string extra;
    if (!(stream >> ... >> fields) || stream >> extra)
        throw std::runtime_error("malformed manifest");
}
}

Weights::Weights(const std::filesystem::path& directory) {
    const auto manifest = directory / "manifest.tsv";
    if (std::filesystem::file_size(manifest) > 65536)
        throw std::runtime_error("manifest too large");
    std::ifstream file(manifest);
    std::string line, magic, rev, dtype;
    std::getline(file, line);
    parse(line, magic, profile_, rev, dtype);
    if (magic != "INFERNO1" || dtype != "f32le")
        throw std::runtime_error("unsupported format");
    auto required = schema(profile_, rev);
    std::size_t total = 0;
    while (std::getline(file, line)) {
        std::string name;
        std::size_t rows, cols, offset, length;
        parse(line, name, rows, cols, offset, length);
        const auto it = required.find(name);
        if (it == required.end())
            throw std::runtime_error("unknown or duplicate tensor: " + name);
        if (it->second != std::pair{rows, cols})
            throw std::runtime_error("invalid shape: " + name);
        if (offset != total || length != rows * cols * sizeof(float))
            throw std::runtime_error("invalid byte range: " + name);
        entries_.emplace(name, Entry{rows, cols, total / sizeof(float)});
        total += length;
        required.erase(it);
    }
    if (!file.eof() || !required.empty())
        throw std::runtime_error("incomplete manifest");

    const auto path = directory / "weights.bin";
    if (std::filesystem::file_size(path) != total)
        throw std::runtime_error("payload size mismatch");
    std::ifstream payload(path, std::ios::binary);
    values_.resize(total / sizeof(float));
    if (!payload.read(reinterpret_cast<char*>(values_.data()), total))
        throw std::runtime_error("payload read failed");
}

Tensor Weights::at(std::string_view name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::out_of_range("missing tensor: " + std::string(name));
    const auto& e = it->second;
    return {e.rows, e.cols, Input(values_).subspan(e.start, e.rows * e.cols)};
}
}
