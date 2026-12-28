#include "../src/model/prefix_score.hpp"

#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace inferno::detail;
using namespace inferno::detail::scoring;
using IDs = std::vector<int>;
using Index = std::map<IDs, Usage, ByTokens>;

void check(bool ok, const char* label) {
    if (!ok)
        throw std::runtime_error(label);
}

void near(double actual, double expected) {
    check(std::abs(actual - expected) <= 1e-12 * std::max(1.0, std::abs(expected)),
          "unexpected numerical result");
}

template<class F>
void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid scoring input accepted");
}

void cost_model() {
    const PrefillCost cost(2, 0.5, 3, 0.25);
    // Positions 5 and 6 attend to 5 + 6 rows, not just the three suffix pairs.
    near(cost.marginal_ms(6, 4), 2 * 2 + 11 * 0.5 + 3 - 2 * 0.25);
    near(cost.marginal_ms(1, 0), 2 + 0.5 + 3 - 0.25);
    near(PrefillCost(1, 0, 0, 2).marginal_ms(4, 2), 0);
    const auto model = PrefillCost::smollm2(37, 748.5688);
    near(model.marginal_ms(37, 0), 748.5688);
    // One unit per MAC, derived independently from the pinned matrix sizes.
    const auto macs = PrefillCost::smollm2(1, 106168320 + 34560 + 28311552);
    near(macs.marginal_ms(2, 1), 106168320 + 2 * 34560 + 28311552);
    check(model.marginal_ms(max_positions, max_positions - 1) > model.marginal_ms(1, 0),
          "late attention is more expensive");
    rejects([&] { cost.marginal_ms(0, 0); });
    rejects([&] { cost.marginal_ms(5, 5); });
    rejects([&] { cost.marginal_ms(max_positions + 1, 0); });
    rejects([] { PrefillCost::smollm2(0, 1); });
    rejects([] { PrefillCost::smollm2(1, 0); });
    rejects([] { PrefillCost(1, -1, 0, 0); });
    rejects([] { PrefillCost(1, 0, std::numeric_limits<double>::infinity(), 0); });
    rejects([] { PrefillCost(1, 0, 0, std::numeric_limits<double>::quiet_NaN()); });
}

void recency_and_ranking() {
    Demand older(1);
    near(older.at(1), 1);
    near(older.at(65), 0.5);
    // Probing a future score must not change the accumulated history.
    near(older.at(129), 0.25);
    older.record_hit(65);
    near(older.at(65), 1.5);
    near(older.at(129), 0.75);
    rejects([&] { older.record_hit(65); });
    rejects([&] { older.at(63); });

    const PrefillCost linear(1, 0, 0, 0);
    auto score = [&](std::size_t n, std::size_t o, std::size_t bytes, const Demand& d) {
        return retention(linear, n, o, bytes, d, 129);
    };
    const Demand recent(129);
    const auto unit = score(1, 0, 10, recent);
    check(score(1, 0, 10, older).evict_before(unit), "old popularity did not fade");
    check(score(1, 0, 20, recent).evict_before(unit), "byte normalization");
    rejects([&] { score(1, 0, 0, recent); });

    // Linear cost and proportional bytes cancel length. Equal-size histories
    // reduce to decayed frequency ordering unless overlap changes the cost.
    near(score(100, 0, 1000, recent).ms_per_byte, unit.ms_per_byte);
    near(score(100, 90, 1000, recent).ms_per_byte, unit.ms_per_byte / 10);
    const auto first = score(1, 0, 10, Demand(65));
    const auto second = score(1, 0, 20, recent);
    check(first.evict_before(second), "older last use must break ties");
    auto same_time = second;
    --same_time.inserted;
    check(same_time.evict_before(second) && !second.evict_before(second), "insertion tie");
}

void rescoring() {
    const IDs a{1,2,3,4,5,6}, b{1,2,3,4,5,7}, c{8,9,10,11,12,13};
    Index index;
    for (const auto& ids : {a, b, c})
        index[ids].bytes = 1000;
    const PrefillCost linear(1, 0, 0, 0);
    auto rank = [&](const IDs& ids) {
        return score_entry(index, index.find(ids), linear, Demand(1), 1);
    };
    check(rank(a).overlap == 5 && rank(b).overlap == 5 && rank(c).overlap == 0,
          "predecessor or successor lookup");
    check(rank(a).evict_before(rank(c)), "redundant prompt protected over unique one");
    const auto before = rank(b);
    index.erase(a);
    near(rank(b).ms_per_byte, 6 * before.ms_per_byte);
    check(rank(b).overlap == 0, "stale overlap after eviction");
    rejects([&] { rank(a); });
    index[{1,2,3}].bytes = 500;
    check(rank({1,2,3}).overlap == 2 && rank(b).overlap == 3, "endpoint logits");

    // Exercise near-context-length keys without allocating hundreds of MiB of KV.
    IDs left(max_positions - 1, 40), right = left;
    right.back() = 41;
    index[left].bytes = index[right].bytes = 1000;
    check(rank(left).overlap == left.size() - 1 && rank(right).overlap == left.size() - 1,
          "long sibling overlap");
    index.erase(left);
    check(rank(right).overlap == 0, "long sibling removal");
}

// Use the same node type and measured charge as the M5.3 index. The
// snapshots below are synthetic. The scorer only reads their token IDs.
void snapshot_scores() {
    NodeMemory nodes;
    std::pmr::map<Snapshot, Usage, ByTokens> index(&nodes);
    std::vector<LayerKV> state;
    for (std::size_t i = 0; i < layers; ++i) {
        auto& layer = state.emplace_back(6);
        layer.extend(6);
        std::fill(layer.keys().begin(), layer.keys().end(), 0.f);
        std::fill(layer.values().begin(), layer.values().end(), 0.f);
    }
    const std::vector<float> logits(vocabulary);
    for (const IDs& ids : {IDs{1,2,3,4,5,6}, IDs{1,2,3,4,5,7}, IDs{8,9,10,11,12,13}}) {
        const auto before = nodes.live();
        auto it = index.emplace(Snapshot(ids, state, logits), Usage{}).first;
        it->second.bytes = nodes.live() - before + it->first.allocated_bytes();
    }
    const auto cost = PrefillCost::smollm2(37, 748.5688);
    const Demand demand(1);
    const auto shared = score_entry(index, index.begin(), cost, demand, 1);
    const auto unique = score_entry(index, std::prev(index.end()), cost, demand, 1);
    check(shared.evict_before(unique), "snapshot ranking ignores overlap");
    near(shared.ms_per_byte, cost.marginal_ms(6, 5) / index.begin()->second.bytes);
    std::cout << "Six-token example, estimated marginal ms: shared=" << shared.marginal_ms
              << ", unique=" << unique.marginal_ms << '\n';
}

// Check every nonempty subset of the 14 binary prompts of lengths 1..3
// against a full search independent of the runtime's matching helper.
void exhaustive_overlap() {
    std::vector<IDs> keys;
    for (int n = 1; n <= 3; ++n) {
        for (int mask = 0; mask < (1 << n); ++mask) {
            IDs ids;
            for (int bit = 0; bit < n; ++bit)
                ids.push_back((mask >> bit) & 1);
            keys.push_back(ids);
        }
    }
    const auto cost = PrefillCost::smollm2(5, 100);
    std::size_t checked = 0;
    for (unsigned mask = 1; mask < (1u << keys.size()); ++mask) {
        Index index;
        for (std::size_t i = 0; i < keys.size(); ++i)
            if (mask & (1u << i))
                index[keys[i]].bytes = 1000;
        for (auto it = index.begin(); it != index.end(); ++it) {
            const auto& key = it->first;
            std::size_t best = 0;
            for (const auto& other : index) {
                if (key == other.first)
                    continue;
                std::size_t k = 0;
                while (k + 1 < key.size() && k < other.first.size() && key[k] == other.first[k])
                    ++k;
                best = std::max(best, k);
            }
            const auto score = score_entry(index, it, cost, Demand(0), 1);
            check(score.overlap == best, "neighbor search differs from full scan");
            ++checked;
        }
    }
    check(checked == 114688, "incomplete overlap sweep");
    std::cout << checked << " candidate overlaps match full search\n";
}
}

int main() {
    try {
        cost_model();
        recency_and_ranking();
        rescoring();
        snapshot_scores();
        exhaustive_overlap();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
