// Recombine cropped packings by finding a maximum compatible union of two layers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <unordered_set>
#include <utility>
#include <vector>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
using Bank = std::array<Layout, max_n + 1>;
constexpr double dilation = 1.0 + 2e-9;
constexpr double pitch = 1.0 + 4e-9;
constexpr double wall_gap = 2e-9;
constexpr int cell_width = 33;

struct Layer {
    int source;
    int symmetry;
    Layout tiles;
};

Layout orientation(const Layout& pose, int sym) {
    const int sx = (sym & 1) ? -1 : 1;
    const int sy = (sym & 2) ? -1 : 1;
    Layout result;
    result.reserve(pose.size());
    for (const auto& t : pose) {
        const double x = sx * t.x * dilation;
        const double y = sy * t.y * dilation;
        const double a = sx * sy * t.angle;
        result.push_back(sym & 4 ? tile(y, x, -a) : tile(x, y, a));
    }
    return result;
}

std::uint64_t fingerprint(const Layout& pose) {
    std::vector<std::uint64_t> keys;
    keys.reserve(pose.size());
    for (const auto& t : pose) {
        const auto x = std::uint64_t(std::llround(1e6 * t.x));
        const auto y = std::uint64_t(std::llround(1e6 * t.y));
        const auto a = std::uint64_t(std::llround(1e6 * (2 + std::remainder(t.angle, pi / 2))));
        keys.push_back((x << 48) ^ (y << 24) ^ a ^ (x * 1099511628211ULL));
    }
    std::sort(keys.begin(), keys.end());
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto key : keys) {
        hash = (hash ^ key) * 1099511628211ULL;
    }
    return hash;
}

std::vector<Layer> make_layers(const Bank& bank, int n, double length) {
    std::vector<Layer> layers;
    std::unordered_set<std::uint64_t> seen;
    const auto add = [&](int source, int sym, const Layout& shape) {
        const auto box = bounds(shape);
        std::vector<Layout> placements;
        for (const double ax : {0.0, 0.5, 1.0}) {
            for (const double ay : {0.0, 0.5, 1.0}) {
                const double dx = wall_gap - box[0] + ax * (length - 2 * wall_gap - box[2] + box[0]);
                const double dy = wall_gap - box[1] + ay * (length - 2 * wall_gap - box[3] + box[1]);
                Layout cropped;
                cropped.reserve(shape.size());
                for (auto t : shape) {
                    t.x += dx;
                    t.y += dy;
                    if (std::min(t.x, t.y) >= t.half && std::max(t.x, t.y) + t.half <= length) {
                        cropped.push_back(t);
                    }
                }
                if (!cropped.empty()) {
                    placements.push_back(std::move(cropped));
                }
            }
        }
        std::stable_sort(placements.begin(), placements.end(), [](const Layout& a, const Layout& b) {
            return a.size() > b.size();
        });
        int kept = 0;
        for (auto& placement : placements) {
            if (seen.insert(fingerprint(placement)).second) {
                layers.push_back({source, sym, std::move(placement)});
                if (++kept == 2) {
                    break;
                }
            }
        }
    };

    const int k = int(std::floor(length));
    Layout grid;
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < k; ++i) {
            grid.push_back(tile(0.5 + i * pitch, 0.5 + j * pitch, 0));
        }
    }
    add(0, 0, grid);
    for (int sym = 0; sym < 8; ++sym) {
        for (int m = std::max(1, n - 14); m <= std::min(max_n, n + 12); ++m) {
            if (!bank[m].empty()) {
                add(m, sym, orientation(bank[m], sym));
            }
        }
    }
    std::stable_sort(layers.begin(), layers.end(), [](const Layer& a, const Layer& b) {
        return a.tiles.size() > b.tiles.size();
    });
    return layers;
}

using Cells = std::array<std::vector<int>, cell_width * cell_width>;

Cells bucket(const Layout& tiles) {
    Cells result;
    for (const auto& t : tiles) {
        result[int(t.y) * cell_width + int(t.x)].push_back(int(&t - tiles.data()));
    }
    return result;
}

bool overlap_graph(const Layout& left, const Layout& right, const Cells& cells, std::vector<Edges>& graph) {
    for (int i = 0; i < int(left.size()); ++i) {
        const auto& t = left[i];
        auto& edges = graph[i];
        for (int y = std::max(0, int(t.y - distance_limit)); y <= int(t.y + distance_limit); ++y) {
            for (int x = std::max(0, int(t.x - distance_limit)); x <= int(t.x + distance_limit); ++x) {
                for (const int j : cells[y * cell_width + x]) {
                    if (conflict(t, right[j])) {
                        if (edges.count == int(edges.indexes.size())) {
                            return false;
                        }
                        edges.indexes[edges.count++] = j;
                    }
                }
            }
        }
    }
    return true;
}

struct Search {
    Layout winner;
    int left = 0;
    int right = 0;
    int pairs = 0;
    int largest_layer = 0;
};

Search merge(const Bank& bank, int n, double length) {
    const auto layers = make_layers(bank, n, length);
    Search result;
    if (layers.empty()) {
        return result;
    }
    result.largest_layer = int(layers.front().tiles.size());
    if (result.largest_layer >= n) {
        result.winner = layers.front().tiles;
        result.winner.resize(n);
        result.left = layers.front().source;
        return result;
    }

    std::vector<const Layer*> lefts;
    for (const auto& layer : layers) {
        if (layer.symmetry == 0) {
            lefts.push_back(&layer);
            if (lefts.size() == 24) {
                break;
            }
        }
    }
    for (int j = 0; j < std::min(120, int(layers.size())); ++j) {
        const auto& right = layers[j];
        const auto cells = bucket(right.tiles);
        for (const auto* left : lefts) {
            const int sum = int(left->tiles.size() + right.tiles.size());
            if (left == &right || sum < n) {
                continue;
            }
            ++result.pairs;
            std::vector<Edges> graph(left->tiles.size());
            if (!overlap_graph(left->tiles, right.tiles, cells, graph)) {
                continue;
            }
            Matching matching(graph, int(right.tiles.size()));
            if (sum - matching.solve(sum - n + 1) >= n) {
                result.winner = matching.independent_set(left->tiles, right.tiles);
                result.winner.resize(n);
                result.left = left->source;
                result.right = right.source;
                return result;
            }
        }
    }
    return result;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: layer_merge baseline.csv targets.tsv candidate.csv\n";
        return 2;
    }
    const auto bank = read_layouts(argv[1]);
    std::ifstream targets(argv[2]);
    if (!targets) {
        throw std::runtime_error("Unable to read targets");
    }
    Bank winners;
    std::cout << "n,old_side,target_side,largest_layer,tested_pairs,first_donor,second_donor,candidate_side\n";
    int n = 0;
    double before = 0, frontier = 0;
    while (targets >> n >> before >> frontier) {
        const double length = before - std::max(4e-7, 0.02 * (before - frontier));
        auto result = merge(bank, n, length);
        const double measured = result.winner.empty() ? before : side(result.winner);
        std::cout << std::setprecision(14) << n << ',' << before << ',' << length << ','
                  << result.largest_layer << ',' << result.pairs << ',' << result.left << ','
                  << result.right << ',' << measured << '\n' << std::flush;
        winners[n] = std::move(result.winner);
    }
    std::ofstream out(argv[3]);
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    for (int size = 1; size <= max_n; ++size) {
        for (int j = 0; j < int(winners[size].size()); ++j) {
            const auto& t = winners[size][j];
            out << size * (size - 1) / 2 + j << ',' << size << ',' << j << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}
