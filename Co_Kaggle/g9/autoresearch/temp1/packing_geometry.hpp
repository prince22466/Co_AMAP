#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace packing {
constexpr int max_n = 1000;
constexpr double pi = 3.14159265358979323846;
constexpr double guard = 2e-10;
constexpr double distance_limit = 1.415;

struct Tile {
    double x, y, angle, c, s, half;
};

inline Tile tile(double x, double y, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {x, y, angle, c, s, (std::abs(c) + std::abs(s)) * 0.5};
}

using Layout = std::vector<Tile>;
using Borders = std::array<double, 4>;

inline Borders bounds(const Layout& pose) {
    Borders box{1e100, 1e100, -1e100, -1e100};
    for (const auto& t : pose) {
        box[0] = std::min(box[0], t.x - t.half);
        box[1] = std::min(box[1], t.y - t.half);
        box[2] = std::max(box[2], t.x + t.half);
        box[3] = std::max(box[3], t.y + t.half);
    }
    return box;
}

inline double side(const Layout& pose) {
    const auto b = bounds(pose);
    return std::max(b[2] - b[0], b[3] - b[1]);
}

inline std::array<Layout, max_n + 1> read_layouts(const std::string& path) {
    std::array<Layout, max_n + 1> all;
    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("Can't read " + path);
    }
    while (std::getline(input, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        int id, n, j;
        double x, y, angle;
        if (!(row >> id >> n >> j >> x >> y >> angle) ||
            n < 1 || n > max_n || int(all[n].size()) != j) {
            throw std::runtime_error("Unexpected CSV row in " + path);
        }
        all[n].push_back(tile(x, y, angle));
    }
    for (int n = 1; n <= max_n; ++n) {
        if (!all[n].empty() && int(all[n].size()) != n) {
            throw std::runtime_error("Incomplete puzzle in " + path);
        }
    }
    return all;
}

inline bool conflict(const Tile& a, const Tile& b) {
    const double dx = b.x - a.x, dy = b.y - a.y;
    if (std::max(std::abs(dx), std::abs(dy)) >= a.half + b.half + guard) {
        return false;
    }
    const double c = a.c*b.c + a.s*b.s;
    const double s = a.c*b.s - a.s*b.c;
    const double limit = (1 + std::abs(c) + std::abs(s)) * 0.5 + guard;
    return std::abs(a.c*dx + a.s*dy) < limit && std::abs(-a.s*dx + a.c*dy) < limit &&
           std::abs(b.c*dx + b.s*dy) < limit && std::abs(-b.s*dx + b.c*dy) < limit;
}

}  // namespace packing
