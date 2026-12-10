// Recombine feasible layouts by solving the conflict graph of two placements.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double step = 1.0 + 1e-9;

class CellIndex {
    const Layout& tiles;
    int bins;
    std::vector<int> head;
    std::vector<int> links;

    int index(double x) const {
        return std::clamp(int(x / distance_limit), 0, bins - 1);
    }

public:
    CellIndex(const Layout& layout, double length)
        : tiles(layout), bins(int(length / distance_limit) + 1), head(bins*bins, -1),
          links(layout.size(), -1) {
        for (int i = 0; i < int(tiles.size()); ++i) {
            const auto& t = tiles[i];
            const int cell = index(t.y) * bins + index(t.x);
            links[i] = head[cell];
            head[cell] = i;
        }
    }

    std::vector<Edges> graph(const Layout& other) const {
        std::vector<Edges> result(other.size());
        for (int i = 0; i < int(other.size()); ++i) {
            const auto& t = other[i];
            auto& e = result[i];
            const int x = index(t.x), y = index(t.y);
            for (int r = std::max(0, y - 1); r <= std::min(bins - 1, y + 1); ++r) {
                for (int c = std::max(0, x - 1); c <= std::min(bins - 1, x + 1); ++c) {
                    for (int j = head[r*bins + c]; j >= 0; j = links[j]) {
                        if (conflict(t, tiles[j])) {
                            if (e.count >= int(e.indexes.size())) {
                                throw std::runtime_error("Unexpected number of neighbors");
                            }
                            e.indexes[e.count++] = j;
                        }
                    }
                }
            }
        }
        return result;
    }
};

struct Seed {
    int donor_n, source;
    bool grid;
    Layout pose;
};

Layout variant(const Layout& donor, double length, int symmetry, double fx, double fy) {
    Layout changed;
    changed.reserve(donor.size());
    const double sx = symmetry & 1 ? -1.0 : 1.0;
    const double sy = symmetry & 2 ? -1.0 : 1.0;
    for (const auto& t : donor) {
        double x = sx * t.x, y = sy * t.y, angle = sx * sy * t.angle;
        if (symmetry & 4) {
            std::swap(x, y);
            angle = -angle;
        }
        changed.push_back(tile(x, y, angle));
    }
    const auto box = bounds(changed);
    const double dx = -box[0] + fx * (length - box[2] + box[0]);
    const double dy = -box[1] + fy * (length - box[3] + box[1]);
    for (auto& t : changed) {
        t.x += dx;
        t.y += dy;
    }
    changed.erase(std::remove_if(changed.begin(), changed.end(),
                                [=](const Tile& t) {
        return t.x - t.half < -guard || t.y - t.half < -guard ||
               t.x + t.half > length + guard || t.y + t.half > length + guard;
    }), changed.end());
    return changed;
}

std::uint64_t fingerprint(const Layout& layout) {
    std::vector<std::array<std::int64_t, 3>> places;
    places.reserve(layout.size());
    for (const auto& t : layout) {
        places.push_back({std::llround(t.x * 2e5), std::llround(t.y * 2e5),
                          std::llround(std::remainder(t.angle, pi/2) * 2e5)});
    }
    std::sort(places.begin(), places.end());
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto& t : places) {
        for (auto c : t) {
            hash ^= std::uint64_t(c);
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

void check_variants(int n, int original_n, const Layout& pose, int source, double length,
                    bool grid, std::vector<Seed>& pool, std::set<std::uint64_t>& seen) {
    // Enumerate placements pinned to either wall or midway between them.
    const int min_count = n - std::max(9, int(std::sqrt(n) * 0.65));
    for (int symmetry = 0; symmetry < 8; ++symmetry) {
        for (double fx : {0.0, 0.5, 1.0}) {
            for (double fy : {0.0, 0.5, 1.0}) {
                auto result = variant(pose, length, symmetry, fx, fy);
                if ((grid || int(result.size()) >= min_count)
                    && seen.insert(fingerprint(result)).second) {
                    pool.push_back({original_n, source, grid, std::move(result)});
                }
            }
        }
    }
}

Layout grid_seed(int k) {
    Layout grid;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            grid.push_back(tile(0.5 + i * step, 0.5 + j * step, 0));
        }
    }
    return grid;
}

struct Result {
    Layout pose;
    double length = 1e100;
    int capacity = 0;
    int donors[2] = {};
    int sources[2] = {};
    int attempts = 0;
};

bool record_offer(int n, const Seed& a, const Seed& b, double length, Result& best) {
    const auto graph = CellIndex(a.pose, length).graph(b.pose);
    Matching match(graph, int(a.pose.size()));
    const int nodes = int(a.pose.size() + b.pose.size());
    const int capacity = nodes - match.solve(nodes - n + 1);
    if (capacity < n) {
        return false;
    }
    auto packing = match.independent_set(b.pose, a.pose);
    if (int(packing.size()) != capacity) {
        throw std::runtime_error("Matching and independent set disagree");
    }
    packing.resize(n);
    const double actual = side(packing);
    if (actual < best.length) {
        best.pose = std::move(packing);
        best.length = actual;
        best.capacity = capacity;
        best.donors[0] = a.donor_n;
        best.donors[1] = b.donor_n;
        best.sources[0] = a.source;
        best.sources[1] = b.source;
        return true;
    }
    return false;
}

Result search(int n, double length, const std::vector<std::array<Layout, max_n + 1>>& banks,
              int budget, std::uint32_t random_state) {
    Result best;
    if (length <= std::sqrt(n)) {
        return best;
    }
    std::vector<Seed> pool;
    std::set<std::uint64_t> seen;
    std::set<std::uint64_t> seen_inputs;
    const int low = std::max(1, n - 8);
    const int high = std::min(max_n, n + 7);
    for (int bank = 0; bank < int(banks.size()); ++bank) {
        for (int j = low; j <= high; ++j) {
            const auto& pose = banks[bank][j];
            if (pose.empty() || side(pose) > length + 0.24 ||
                !seen_inputs.insert(fingerprint(variant(pose, side(pose), 0, 0, 0))).second) {
                continue;
            }
            check_variants(n, j, pose, bank, length, false, pool, seen);
        }
    }
    const int first_grid = int(pool.size());
    const int k = int(std::floor(length / step));
    check_variants(n, k*k, grid_seed(k), -1, length, true, pool, seen);
    if (first_grid == 0) {
        return best;
    }
    std::mt19937 rng(random_state);
    std::size_t best_update = 0;
    for (int i = 0; i < budget; ++i) {
        const int index_a = int(rng() % first_grid);
        const int index_b = (i % 5 == 0 && first_grid < int(pool.size()))
            ? first_grid + int(rng() % (pool.size() - first_grid))
            : int(rng() % first_grid);
        if (index_a == index_b) {
            continue;
        }
        const auto& a = pool[index_a];
        const auto& b = pool[index_b];
        ++best.attempts;
        if (record_offer(n, a, b, length, best)) {
            best_update = i;
        }
        if (!best.pose.empty() && std::size_t(i) > best_update + 200) {
            break;
        }
    }
    return best;
}

void save(const std::string& filename, const std::array<Result, max_n + 1>& results) {
    std::ofstream out(filename);
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    for (int n = 1; n <= max_n; ++n) {
        const auto& layout = results[n].pose;
        for (int j = 0; j < int(layout.size()); ++j) {
            const auto& t = layout[j];
            out << n * (n - 1) / 2 + j << ',' << n << ',' << j << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 8) {
        std::cerr << "usage: graft output.csv n_low n_high tries seed target_epsilon baseline.csv [donors.csv ...]\n";
        return 2;
    }
    std::vector<std::array<Layout, max_n + 1>> banks;
    for (int i = 7; i < argc; ++i) {
        banks.push_back(read_layouts(argv[i]));
    }
    const int start = std::stoi(argv[2]), end = std::stoi(argv[3]);
    const int search_budget = std::stoi(argv[4]);
    const std::uint32_t seed = std::stoul(argv[5]);
    const double epsilon = std::stod(argv[6]);
    std::array<Result, max_n + 1> results;
    double gain = 0;
    int attempts = 0;
    std::cout << "n,baseline,side,donor_a,donor_b,bank_a,bank_b,capacity,score_gain\n";
    for (int n = start; n <= end; ++n) {
        const auto& baseline = banks.front()[n];
        const double ceiling = std::ceil(std::sqrt(n));
        const double old = baseline.empty() ? ceiling : std::min(ceiling, side(baseline));
        auto result = search(n, old - epsilon, banks, search_budget, seed + n);
        attempts += result.attempts;
        if (!result.pose.empty()) {
            const double change = (old - result.length) / std::sqrt(n);
            gain += change;
            std::cout << n << ',' << std::setprecision(13) << old << ',' << result.length << ','
                      << result.donors[0] << ',' << result.donors[1] << ',' << result.sources[0]
                      << ',' << result.sources[1] << ',' << result.capacity << ',' << change << std::endl;
            results[n] = std::move(result);
            save(argv[1], results);
        }
        if (n % 20 == 0 || n == end) {
            std::cout << "up to " << n << ", " << attempts << " grafts, score gain "
                      << std::setprecision(11) << gain << std::endl;
        }
    }
    save(argv[1], results);
}
