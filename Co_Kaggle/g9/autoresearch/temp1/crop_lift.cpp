// Search rectangles carved out of existing layouts, then fill outside strips.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int max_n = 1000;
constexpr double gap = 2.5e-8;
constexpr double grid_step = 1.0 + gap;
constexpr double edge_band = 2e-6;
constexpr double min_gain = 5e-8;

struct Tile {
    double x, y, angle;
    std::array<double, 4> edges;
};

Tile make_tile(double x, double y, double angle) {
    const double half = (std::abs(std::cos(angle)) + std::abs(std::sin(angle))) / 2;
    return {x, y, angle, {x - half, y - half, -x - half, -y - half}};
}

using Packing = std::vector<Tile>;
using Indexes = std::vector<int>;
using Limits = std::array<double, 4>;

std::array<Packing, max_n + 1> read_packings(const std::string& path) {
    std::array<Packing, max_n + 1> result;
    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("Cannot read " + path);
    }
    while (std::getline(input, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        int id, n, square_id;
        double x, y, angle;
        if (!(row >> id >> n >> square_id >> x >> y >> angle) ||
            n < 1 || n > max_n || square_id != int(result[n].size())) {
            throw std::runtime_error("Unexpected CSV row in " + path);
        }
        result[n].push_back(make_tile(x, y, angle));
    }
    for (int n = 1; n <= max_n; ++n) {
        if (!result[n].empty() && int(result[n].size()) != n) {
            throw std::runtime_error("Incomplete puzzle in " + path);
        }
    }
    return result;
}

Limits tight_limits(const Packing& packing, const Indexes& indexes) {
    Limits lower;
    lower.fill(std::numeric_limits<double>::infinity());
    for (int j : indexes) {
        for (int side = 0; side < 4; ++side) {
            lower[side] = std::min(lower[side], packing[j].edges[side]);
        }
    }
    return lower;
}

Indexes all_indexes(const Packing& packing) {
    Indexes indexes;
    for (int j = 0; j < int(packing.size()); ++j) {
        indexes.push_back(j);
    }
    return indexes;
}

double bounding_side(const Packing& packing) {
    const auto limits = tight_limits(packing, all_indexes(packing));
    return std::max(-limits[0] - limits[2], -limits[1] - limits[3]);
}

struct Best {
    double side;
    int source_n = 0;
    Packing tiles;
};

void add_strips(const Packing& seed, const Indexes& core, const Limits& limits,
                int target_n, int x_strips, int y_strips, int grid_size,
                std::array<Best, max_n + 1>& best, double length) {
    Packing full;
    for (int j : core) {
        const auto& t = seed[j];
        full.push_back(make_tile(t.x - limits[0] + x_strips * grid_step,
                                 t.y - limits[1] + y_strips * grid_step, t.angle));
    }
    for (int x = 0; x < grid_size; ++x) {
        for (int y = 0; y < grid_size; ++y) {
            if (x < x_strips || y < y_strips) {
                full.push_back(make_tile(0.5 + x * grid_step, 0.5 + y * grid_step, 0.0));
            }
        }
    }
    if (int(full.size()) != target_n) {
        throw std::runtime_error("Computed strip capacity differs from generated tiles");
    }
    // At most an unused outer stripe is removed. Preserve every core tile first.
    for (int n = std::min(target_n, max_n); n >= int(core.size()); --n) {
        if (length + min_gain >= best[n].side) {
            break;
        }
        const Packing subset(full.begin(), full.begin() + n);
        best[n] = {bounding_side(subset), int(seed.size()), subset};
    }
}

void test_core(const Packing& seed, const Indexes& core, const Limits& limits,
               std::array<Best, max_n + 1>& best) {
    const double w = -limits[0] - limits[2];
    const double h = -limits[1] - limits[3];
    const int difference = int(std::floor(std::abs(w - h) / grid_step));
    const int core_n = int(core.size());
    for (int offset = difference; offset <= difference + 1; ++offset) {
        const int base_x = h > w ? offset : 0;
        const int base_y = w >= h ? offset : 0;
        const double base_side = std::max(w + grid_step * base_x, h + grid_step * base_y);
        for (int shift = 0; shift <= 31; ++shift) {
            const double length = base_side + grid_step * shift;
            const int grid_size = int(std::floor((length + gap) / grid_step));
            if (grid_size > 31) {
                break;
            }
            const int dx = base_x + shift;
            const int dy = base_y + shift;
            const int count = core_n + grid_size * grid_size - (grid_size - dx) * (grid_size - dy);
            if (count > 1150) {
                break;
            }
            if (length + min_gain < best[std::min(count, max_n)].side) {
                add_strips(seed, core, limits, count, dx, dy, grid_size, best, length);
            }
        }
    }
}

void crop(const Packing& seed, const Indexes& core, int depth,
          std::set<Limits>& seen, std::array<Best, max_n + 1>& best) {
    if (core.size() < 5 || seed.size() - core.size() > 200) {
        return;
    }
    const auto limits = tight_limits(seed, core);
    if (!seen.insert(limits).second) {
        return;
    }
    test_core(seed, core, limits, best);
    if (depth == 0) {
        return;
    }
    for (int direction = 0; direction < 4; ++direction) {
        Indexes next;
        for (int j : core) {
            if (seed[j].edges[direction] > limits[direction] + edge_band) {
                next.push_back(j);
            }
        }
        crop(seed, next, depth - 1, seen, best);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: crop_lift output.csv depth baseline.csv [additional.csv ...]\n";
        return 2;
    }
    const auto baseline = read_packings(argv[3]);
    std::array<Best, max_n + 1> best;
    std::array<double, max_n + 1> original;
    for (int n = 1; n <= max_n; ++n) {
        original[n] = std::ceil(std::sqrt(n));
        if (!baseline[n].empty()) {
            original[n] = std::min(original[n], bounding_side(baseline[n]));
        }
        best[n].side = original[n];
    }
    const int depth = std::stoi(argv[2]);
    for (int arg = 3; arg < argc; ++arg) {
        const auto seeds = arg == 3 ? baseline : read_packings(argv[arg]);
        for (const auto& seed : seeds) {
            if (seed.empty()) {
                continue;
            }
            std::set<Limits> seen;
            crop(seed, all_indexes(seed), depth, seen, best);
        }
        std::cout << "Searched " << argv[arg] << std::endl;
    }
    std::ofstream output(argv[1]);
    output << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    int changes = 0;
    double gain = 0;
    for (int n = 1; n <= max_n; ++n) {
        if (best[n].source_n == 0) {
            continue;
        }
        const auto& selected = best[n];
        gain += (original[n] - selected.side) / std::sqrt(n);
        ++changes;
        std::cout << n << ',' << selected.source_n << ',' << std::setprecision(12)
                  << original[n] << ',' << selected.side << '\n';
        for (int j = 0; j < n; ++j) {
            const auto& t = selected.tiles[j];
            output << n * (n - 1) / 2 + j << ',' << n << ',' << j << ','
                   << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
    std::cout << "Changed " << changes << " packings, predicted gain " << gain << std::endl;
}
