// Maximum independent sets of two compatible layers with different orientations.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_matching.hpp"

namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double spacing = 1.0 + 5e-8;
constexpr double margin = 1e-8;
constexpr int max_n = 1000;

struct Tile {
    double x, y, angle;
};

struct Shape {
    int intercept_x, intercept_y;
    double slope_x, slope_y;
};

using Layout = std::vector<Tile>;
using Lists = std::vector<std::vector<int>>;

Layout axes(int k, double side, const Shape& shape) {
    const double offset = side - (1 + (k - 1) * spacing);
    Layout result;
    result.reserve(k * k);
    for (int j = 0; j < k; ++j) {
        const double cut_x = shape.intercept_x + shape.slope_x * (j - (k - 1.0) / 2);
        for (int i = 0; i < k; ++i) {
            const double cut_y = shape.intercept_y + shape.slope_y * (i - (k - 1.0) / 2);
            result.push_back({0.5 + i * spacing + (i >= cut_x ? offset : 0),
                              0.5 + j * spacing + (j >= cut_y ? offset : 0), 0.0});
        }
    }
    return result;
}

Layout tilted(double side, double angle, double phase_u, double phase_v) {
    const double c = std::cos(angle), s = std::sin(angle);
    const double half = (c + s) / 2;
    const int width = int(std::ceil(side));
    Layout result;
    for (int i = -width; i <= width; ++i) {
        const double u = (i + phase_u) * spacing;
        // Intersect the interval of lattice v values with both walls.
        const double radius = side / 2 - half;
        const double v_lo = std::max((u*c - radius) / s, (-radius - u*s) / c);
        const double v_hi = std::min((u*c + radius) / s, (radius - u*s) / c);
        const int low = int(std::ceil(v_lo / spacing - phase_v));
        const int high = int(std::floor(v_hi / spacing - phase_v));
        for (int j = low; j <= high; ++j) {
            const double v = (j + phase_v) * spacing;
            result.push_back({side / 2 + u*c - v*s, side / 2 + u*s + v*c, angle});
        }
    }
    return result;
}

bool conflict(const Tile& a, const Tile& b, double c, double s) {
    const double dx = a.x - b.x, dy = a.y - b.y;
    const double support = (1 + c + s) / 2 + margin;
    return std::abs(dx) < support && std::abs(dy) < support &&
           std::abs(c * dx + s * dy) < support && std::abs(-s * dx + c * dy) < support;
}

std::vector<Edges> make_graph(const Layout& rotated, const Layout& orthogonal, int k,
                              double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    const double support = (1 + c + s) / 2 + margin;
    std::vector<Edges> graph(rotated.size());
    for (int a = 0; a < int(rotated.size()); ++a) {
        const auto& tile = rotated[a];
        const int x0 = std::max(0, int(std::ceil(tile.x - support - 1.5)));
        const int y0 = std::max(0, int(std::ceil(tile.y - support - 1.5)));
        const int x1 = std::min(k - 1, int(std::floor(tile.x + support - 0.5)));
        const int y1 = std::min(k - 1, int(std::floor(tile.y + support - 0.5)));
        auto& edges = graph[a];
        for (int j = y0; j <= y1; ++j) {
            for (int i = x0; i <= x1; ++i) {
                const int b = j * k + i;
                if (conflict(tile, orthogonal[b], c, s)) {
                    if (edges.count == int(edges.indexes.size())) {
                        throw std::runtime_error("Too many candidate neighbors");
                    }
                    edges.indexes[edges.count++] = b;
                }
            }
        }
    }
    return graph;
}

double measured_side(const Layout& rows) {
    double left = 1e100, bottom = 1e100, right = -1e100, top = -1e100;
    for (const auto& t : rows) {
        const double half = (std::abs(std::cos(t.angle)) + std::abs(std::sin(t.angle))) / 2;
        left = std::min(left, t.x - half);
        right = std::max(right, t.x + half);
        bottom = std::min(bottom, t.y - half);
        top = std::max(top, t.y + half);
    }
    return std::max(right - left, top - bottom);
}

std::array<double, max_n + 1> read_targets(const std::string& filename) {
    std::array<double, max_n + 1> side{};
    std::ifstream input(filename);
    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("Unable to read targets");
    }
    for (int n = 1; n <= max_n; ++n) {
        if (!std::getline(input, line) || std::stoi(line) != n) {
            throw std::runtime_error("Missing or out-of-order targets");
        }
        side[n] = std::stod(line.substr(line.find_last_of(',') + 1));
    }
    return side;
}

std::vector<Shape> shapes(int k) {
    std::vector<Shape> result;
    const int center = k / 2;
    const int quarter = std::max(1, k / 5);
    for (int x : {center - quarter, center, center + quarter}) {
        for (int y : {center - quarter, center, center + quarter}) {
            for (double sx : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
                for (double sy : {-1.0, 0.0, 1.0}) {
                    result.push_back({x, y, sx, sy});
                }
            }
        }
    }
    result.push_back({0, 0, 0.0, 0.0});
    return result;
}

void save(const std::string& filename, const std::array<Layout, max_n + 1>& layouts) {
    std::ofstream out(filename);
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    for (int n = 1; n <= max_n; ++n) {
        for (int j = 0; j < int(layouts[n].size()); ++j) {
            const auto& t = layouts[n][j];
            out << n * (n - 1) / 2 + j << ',' << n << ',' << j << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: seam_match baseline_sides.csv output.csv k_low k_high k_stride\n";
        return 2;
    }
    const auto original = read_targets(argv[1]);
    auto scores = original;
    std::array<Layout, max_n + 1> layouts;
    const int phases = 3;
    const std::array<double, 8> angle_degrees = {45, 43.5, 41, 38, 34, 30, 25, 20};
    int64_t attempts = 0;
    for (int k = std::stoi(argv[3]); k <= std::stoi(argv[4]); k += std::stoi(argv[5])) {
        int band_max = k*k;
        const auto shape_bank = shapes(k);
        for (int n = k*k + 1; n <= std::min(max_n, k*k + 2*k); ++n) {
            if (n > k*k + 3 && original[n] > k + 0.94) {
                break;
            }
            double length = original[n] - 0.00015;
            if (length <= k || (n > k*k + 1 && original[n] == original[n-1])) {
                continue;
            }
            std::vector<Layout> left_grid;
            for (const auto& shape : shape_bank) {
                left_grid.push_back(axes(k, length, shape));
            }
            for (double deg : angle_degrees) {
                const double angle = deg * (pi / 180);
                for (int u = 0; u < phases; ++u) {
                    for (int v = 0; v < phases; ++v) {
                        const auto rot = tilted(length, angle, double(u) / phases, double(v) / phases);
                        for (const auto& grid : left_grid) {
                            const auto graph = make_graph(rot, grid, k, angle);
                            Matching matching(graph, int(grid.size()));
                            const int capacity = int(rot.size() + grid.size()) -
                                                 matching.solve(int(rot.size()) + 1);
                            ++attempts;
                            band_max = std::max(band_max, capacity);
                            if (capacity < n) {
                                continue;
                            }
                            const auto chosen = matching.independent_set(rot, grid);
                            if (int(chosen.size()) != capacity) {
                                throw std::runtime_error("Independent set size disagrees with matching");
                            }
                            for (int m = n; m <= std::min(capacity, max_n); ++m) {
                                Layout offer(chosen.begin(), chosen.begin() + m);
                                const double side = measured_side(offer);
                                if (side < scores[m] - 1e-7) {
                                    std::cout << m << ',' << std::setprecision(13)
                                              << scores[m] << ',' << side << ',' << deg << '\n';
                                    scores[m] = side;
                                    layouts[m] = std::move(offer);
                                }
                            }
                        }
                    }
                }
            }
        }
        double gain = 0;
        for (int n = 1; n <= max_n; ++n) {
            gain += (original[n] - scores[n]) / std::sqrt(n);
        }
        save(argv[2], layouts);
        std::cout << "k=" << k << ", max count " << band_max << ", attempts " << attempts
                  << ", score gain " << std::setprecision(11) << gain << std::endl;
    }
}
