#include "inferno/weights.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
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
    const bool mixed = magic == "INFERNO2" && dtype == "i8row-f32le";
    if (!mixed && (magic != "INFERNO1" || dtype != "f32le"))
        throw std::runtime_error("unsupported format");
    auto required = schema(profile_, rev);
    std::size_t total = 0, floats = 0, codes = 0;
    std::vector<const Entry*> order;
    while (std::getline(file, line)) {
        std::string name;
        std::size_t rows, cols, offset, length;
        std::string kind;
        std::size_t scale_offset = 0, scale_bytes = 0;
        if (mixed)
            parse(line, name, rows, cols, offset, length, kind, scale_offset, scale_bytes);
        else
            parse(line, name, rows, cols, offset, length);
        const auto it = required.find(name);
        if (it == required.end())
            throw std::runtime_error("unknown or duplicate tensor: " + name);
        if (it->second != std::pair{rows, cols})
            throw std::runtime_error("invalid shape: " + name);
        const bool quant = mixed && cols > 1;
        if (mixed && kind != (quant ? "i8" : "f32le"))
            throw std::runtime_error("invalid tensor type: " + name);
        if (offset != total || length != rows * cols * (quant ? 1 : sizeof(float)))
            throw std::runtime_error("invalid byte range: " + name);
        if (scale_offset != (quant ? offset + length : 0) ||
            scale_bytes != (quant ? rows * sizeof(float) : 0))
            throw std::runtime_error("invalid scale range: " + name);
        auto entry = entries_.emplace(name, Entry{rows, cols, quant ? codes : floats,
                                                  floats, quant});
        order.push_back(&entry.first->second);
        if (quant) codes += rows * cols;
        floats += quant ? rows : rows * cols;
        total += length + scale_bytes;
        required.erase(it);
    }
    if (!file.eof() || !required.empty())
        throw std::runtime_error("incomplete manifest");

    const auto path = directory / "weights.bin";
    if (std::filesystem::file_size(path) != total)
        throw std::runtime_error("payload size mismatch");
    std::ifstream payload(path, std::ios::binary);
    values_.resize(floats);
    codes_.resize(codes);
    auto read = [&](auto* dest, std::size_t count) {
        if (!payload.read(reinterpret_cast<char*>(dest), count * sizeof(*dest)))
            throw std::runtime_error("payload read failed");
    };
    // Manifest order can differ from the map's lexical order.
    for (const auto* e : order) {
        const auto count = e->rows * e->cols;
        if (!e->quantized) {
            read(values_.data() + e->start, count);
            continue;
        }
        auto* q = codes_.data() + e->start;
        auto* scales = values_.data() + e->scale_start;
        read(q, count);
        read(scales, e->rows);
        if (std::find(q, q + count, -128) != q + count)
            throw std::runtime_error("invalid symmetric INT8 code");
        for (std::size_t i = 0; i < e->rows; ++i)
            if (!std::isfinite(scales[i]) || scales[i] <= 0)
                throw std::runtime_error("invalid row scale");
    }
}

const Weights::Entry& Weights::lookup(std::string_view name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end())
        throw std::out_of_range("missing tensor: " + std::string(name));
    return it->second;
}

Tensor Weights::at(std::string_view name) const {
    const auto& e = lookup(name);
    if (e.quantized)
        throw std::runtime_error("INT8 tensor requires quantized_at(): " + std::string(name));
    return {e.rows, e.cols, Input(values_).subspan(e.start, e.rows * e.cols)};
}

QuantizedTensor Weights::quantized_at(std::string_view name) const {
    const auto& e = lookup(name);
    if (!e.quantized)
        throw std::runtime_error("expected INT8 tensor: " + std::string(name));
    return {e.rows, e.cols, std::span(codes_).subspan(e.start, e.rows * e.cols),
            Input(values_).subspan(e.scale_start, e.rows)};
}
}
