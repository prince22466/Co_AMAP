// Generate new soft packings from independently phased upright and tilted layers.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

extern "C" double packing_energy(const double*, int, double, double, double*, double*);

namespace {
using namespace packing;
constexpr double cell = 1.5;

struct Bin {
    std::vector<int> head, next;
    int bins;

    explicit Bin(const Layout& pose, double length)
        : next(pose.size(), -1), bins(int(length / cell) + 1) {
        head.assign(bins*bins, -1);
        for (int j = 0; j < int(pose.size()); ++j) {
            const int key = index(pose[j].y) * bins + index(pose[j].x);
            next[j] = head[key];
            head[key] = j;
        }
    }

    int index(double x) const {
        return std::clamp(int(x / cell), 0, bins - 1);
    }
};

std::vector<Edges> graph(const Layout& tilt, const Layout& grid, const Bin& bin, double slack) {
    std::vector<Edges> edges(tilt.size());
    for (int i = 0; i < int(tilt.size()); ++i) {
        const auto& a = tilt[i];
        const int ax = bin.index(a.x), ay = bin.index(a.y);
        for (int y = std::max(0, ay-1); y <= std::min(bin.bins-1, ay+1); ++y) {
            for (int x = std::max(0, ax-1); x <= std::min(bin.bins-1, ax+1); ++x) {
                for (int j = bin.head[y*bin.bins+x]; j >= 0; j = bin.next[j]) {
                    const auto& b = grid[j];
                    const double dx = b.x-a.x, dy = b.y-a.y;
                    const double support = 0.5 + a.half - slack;
                    if (std::abs(dx) < support && std::abs(dy) < support &&
                        std::abs(a.c*dx + a.s*dy) < support &&
                        std::abs(-a.s*dx + a.c*dy) < support) {
                        auto& set = edges[i];
                        if (set.count >= int(set.indexes.size())) {
                            throw std::runtime_error("Too many intersecting positions");
                        }
                        set.indexes[set.count++] = j;
                    }
                }
            }
        }
    }
    return edges;
}

Layout orthogonal(int k, double length, double pitch, double dx, double dy, double sx, double sy) {
    Layout result;
    const double jump = length - (1 + pitch*(k-1));
    for (int y = 0; y < k; ++y) {
        for (int x = 0; x < k; ++x) {
            const double x_boundary = dx + sx * (y - k/2.0);
            const double y_boundary = dy + sy * (x - k/2.0);
            result.push_back(tile(0.5 + x*pitch + (x >= x_boundary ? jump : 0),
                                  0.5 + y*pitch + (y >= y_boundary ? jump : 0), 0));
        }
    }
    return result;
}

Layout oblique(double length, double pitch, double angle, double pu, double pv,
               int style, double row_shear) {
    Layout result;
    const int scale = int(length) + 2;
    const auto t = tile(0, 0, angle);
    const bool shear = style & 1;
    const double skew = style & 2 ? -1.0 : 1.0;
    for (int i = -scale; i <= scale; ++i) {
        for (int j = -scale; j <= scale; ++j) {
            const double u = (i + pu) * pitch, v = (j + pv) * pitch;
            const double x = shear ? u/t.c + skew*v*t.s : u*t.c - v*t.s;
            const double y = shear ? v*(t.c + row_shear) : u*t.s + v*t.c;
            const double px = length/2 + x, py = length/2 + y;
            if (px >= t.half && py >= t.half && px <= length-t.half && py <= length-t.half) {
                result.push_back(tile(px, py, shear ? -skew*angle : angle));
            }
        }
    }
    return result;
}

double energy(const Layout& pose, double length) {
    std::vector<double> xyz;
    for (auto t : pose) {
        xyz.push_back(t.x);
        xyz.push_back(t.y);
        xyz.push_back(t.angle);
    }
    std::vector<double> g(xyz.size());
    double worst = 0;
    return packing_energy(xyz.data(), int(pose.size()), length, 0.0, g.data(), &worst);
}

struct Seed {
    double pressure;
    int tilt_count, style;
    Layout pose;
};

std::vector<Seed> search(int n, int trials, int keep, double length, std::mt19937& rng) {
    const int k = int(std::floor(length));
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const std::array<double, 9> angles{pi/4, pi/4-0.017, 0.728, 0.66, 0.59, 0.52, 0.46, 0.40, 0.33};
    std::vector<Seed> elite;
    std::size_t next_sample = 0;
    for (int i = 0; i < trials; ++i) {
        const int style = rng() % 4;
        const double a = angles[rng()%angles.size()] + (unit(rng)-0.5)*0.024;
        const double soften = 0.009 + unit(rng)*0.073;
        const double slope = unit(rng) * 2 - 1;
        const double other_slope = unit(rng) * 2 - 1;
        const double pitch = 1.0 - soften * 0.3;
        const auto grid = orthogonal(k, length, pitch, k*(0.2+0.6*unit(rng)), k*(0.2+0.6*unit(rng)),
                                     slope, other_slope);
        const auto tilted = oblique(length, 1.0 - soften*0.25, a, unit(rng), unit(rng),
                                    style, -0.003 + unit(rng)*0.020);
        const auto edges = graph(tilted, grid, Bin(grid, length), soften);
        Matching solve(edges, int(grid.size()));
        const int total = int(grid.size() + tilted.size());
        const int capacity = total - solve.solve(total - n + 1);
        if (capacity < n) {
            continue;
        }
        auto assembled = solve.independent_set(tilted, grid);
        if (int(assembled.size()) != capacity) {
            throw std::runtime_error("Independent set disagrees with the packing count");
        }
        assembled.resize(n);
        const int sloped = int(std::count_if(assembled.begin(), assembled.end(),
                                            [](Tile t) { return std::abs(t.angle) > 0.001; }));
        const double e = energy(assembled, length);
        if (e > 0.15 || sloped < 6) {
            continue;
        }
        if (std::none_of(elite.begin(), elite.end(), [&](const Seed& seed) {
            return std::abs(seed.pressure-e) < 1e-8 && seed.tilt_count == sloped;
        })) {
            elite.push_back({e, sloped, style, std::move(assembled)});
            std::sort(elite.begin(), elite.end(), [](const Seed& lhs, const Seed& rhs) {
                return lhs.pressure < rhs.pressure;
            });
            if (int(elite.size()) > keep) {
                elite.pop_back();
            }
            ++next_sample;
        }
    }
    std::cout << n << ',' << next_sample << ',' << elite.size() << ','
              << (elite.empty() ? -1.0 : elite.front().pressure) << std::endl;
    return elite;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: layer_seeds baseline.csv n_low n_high trials keep output.csv\n";
        return 2;
    }
    const auto baseline = read_layouts(argv[1]);
    std::ofstream out(argv[6]);
    out << "n,seed,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    const int start = std::stoi(argv[2]), end = std::stoi(argv[3]);
    const int trials = std::stoi(argv[4]), keep = std::stoi(argv[5]);
    std::mt19937 rng(17011);
    for (int n = start; n <= end; ++n) {
        if (baseline[n].empty()) {
            continue;
        }
        const double length = side(baseline[n]) - 0.007;
        const auto candidates = search(n, trials, keep, length, rng);
        for (int i = 0; i < int(candidates.size()); ++i) {
            const auto& pose = candidates[i].pose;
            for (int j = 0; j < n; ++j) {
                const auto t = pose[j];
                out << n << ',' << i << ',' << j << ',' << t.x << ',' << t.y << ',' << t.angle << '\n';
            }
        }
    }
}
