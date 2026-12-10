// Look for a single additional square at vertices of the free-centre region.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <vector>

#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double dilation = 1.0 + 1e-8;

struct Point {
    double x, y;
    Point operator+(Point b) const { return {x + b.x, y + b.y}; }
    Point operator-(Point b) const { return {x - b.x, y - b.y}; }
    Point operator*(double s) const { return {x * s, y * s}; }
};

struct Polygon {
    Point center;
    std::vector<Point> vertices;
};

double cross(Point a, Point b) {
    return a.x * b.y - a.y * b.x;
}

std::array<Point, 4> corners(const Tile& t) {
    const Point a{(t.c - t.s) / 2, (t.s + t.c) / 2};
    const Point b{(-t.c - t.s) / 2, (-t.s + t.c) / 2};
    return {a, b, a * -1.0, b * -1.0};
}

std::vector<Point> boundary(std::vector<Point> points) {
    std::sort(points.begin(), points.end(), [](Point a, Point b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    std::vector<Point> chain;
    for (Point point : points) {
        while (chain.size() >= 2 &&
               cross(chain.back() - chain[chain.size() - 2], point - chain.back()) <= 1e-13) {
            chain.pop_back();
        }
        chain.push_back(point);
    }
    const auto middle = chain.size();
    for (auto i = points.rbegin() + 1; i < points.rend(); ++i) {
        while (chain.size() > middle &&
               cross(chain.back() - chain[chain.size() - 2], *i - chain.back()) <= 1e-13) {
            chain.pop_back();
        }
        chain.push_back(*i);
    }
    chain.pop_back();
    return chain;
}

std::vector<Polygon> obstacle_polygons(const Layout& pose, const Tile& fixed_angle) {
    std::vector<Polygon> output;
    const auto newer = corners(fixed_angle);
    for (const auto& placed : pose) {
        std::vector<Point> samples;
        const auto older = corners(placed);
        const Point centre{placed.x, placed.y};
        for (auto u : newer) {
            for (auto v : older) {
                samples.push_back(centre + (u + v) * dilation);
            }
        }
        output.push_back({centre, boundary(std::move(samples))});
    }
    std::sort(output.begin(), output.end(), [](const Polygon& a, const Polygon& b) {
        return a.center.x < b.center.x;
    });
    return output;
}

class Neighbors {
    const Layout& tiles;
    std::vector<int> head;
    std::vector<int> next;
    int bins;

    int idx(double x) const {
        return std::clamp(int(x / distance_limit), 0, bins - 1);
    }

public:
    Neighbors(const Layout& layout, double length)
        : tiles(layout), next(layout.size(), -1), bins(int(length / distance_limit) + 1) {
        head.assign(bins * bins, -1);
        for (int j = 0; j < int(layout.size()); ++j) {
            const int key = idx(tiles[j].y) * bins + idx(tiles[j].x);
            next[j] = head[key];
            head[key] = j;
        }
    }

    bool permits(const Tile& candidate) const {
        const int x = idx(candidate.x), y = idx(candidate.y);
        for (int j = std::max(0, y - 1); j <= std::min(bins - 1, y + 1); ++j) {
            for (int i = std::max(0, x - 1); i <= std::min(bins - 1, x + 1); ++i) {
                for (int k = head[j*bins + i]; k >= 0; k = next[k]) {
                    if (conflict(candidate, tiles[k])) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
};

bool intersection(Point a, Point b, Point c, Point d, Point& point) {
    const auto u = b - a, v = d - c;
    const double denom = cross(u, v);
    if (std::abs(denom) < 1e-14) {
        return false;
    }
    const double i = cross(c - a, v) / denom, j = cross(c - a, u) / denom;
    if (i < 0 || j < 0 || i > 1 || j > 1) {
        return false;
    }
    point = a + u * i;
    return true;
}

bool add_one(Layout& pose, double length, double angle) {
    const auto polies = obstacle_polygons(pose, tile(0, 0, angle));
    const Neighbors neighbors(pose, length);
    auto latest = tile(0, 0, angle);
    const double low = latest.half, high = length - low;
    const std::array<Point, 4> walls{{{low, low}, {high, low}, {high, high}, {low, high}}};
    auto feasible = [&](Point p) {
        if (p.x < low - 1e-12 || p.y < low - 1e-12 || p.x > high + 1e-12 || p.y > high + 1e-12) {
            return false;
        }
        latest.x = p.x;
        latest.y = p.y;
        return neighbors.permits(latest);
    };
    for (auto border : walls) {
        if (feasible(border)) {
            pose.push_back(latest);
            return true;
        }
    }
    Point p{};
    for (std::size_t i = 0; i < polies.size(); ++i) {
        const auto& polygon = polies[i];
        const auto& a = polygon.vertices;
        for (std::size_t k = 0; k < a.size(); ++k) {
            const auto v = a[k], u = a[(k + 1) % a.size()];
            if (feasible(v)) {
                pose.push_back(latest);
                return true;
            }
            for (int w = 0; w < 4; ++w) {
                if (intersection(v, u, walls[w], walls[(w + 1) % 4], p) && feasible(p)) {
                    pose.push_back(latest);
                    return true;
                }
            }
        }
        for (std::size_t j = i + 1; j < polies.size(); ++j) {
            const auto delta = polies[j].center - polygon.center;
            if (delta.x > 2.829) {
                break;
            }
            if (std::abs(delta.y) > 2.829) {
                continue;
            }
            const auto& b = polies[j].vertices;
            for (std::size_t k = 0; k < a.size(); ++k) {
                for (std::size_t m = 0; m < b.size(); ++m) {
                    if (intersection(a[k], a[(k + 1) % a.size()], b[m], b[(m + 1) % b.size()], p)
                        && feasible(p)) {
                        pose.push_back(latest);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

Layout attempt(const Layout& original, double length, const std::vector<double>& angle_grid) {
    const auto box = bounds(original);
    for (double ax : {0.0, 0.5, 1.0}) {
        for (double ay : {0.0, 0.5, 1.0}) {
            auto pose = original;
            const double dx = -box[0] + ax * (length - box[2] + box[0]);
            const double dy = -box[1] + ay * (length - box[3] + box[1]);
            for (auto& t : pose) {
                t.x += dx;
                t.y += dy;
            }
            for (double angle : angle_grid) {
                if (add_one(pose, length, angle)) {
                    return pose;
                }
            }
        }
    }
    return {};
}

void save(const std::string& path, const std::array<Layout, max_n + 1>& layouts) {
    std::ofstream out(path);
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
    if (argc != 5) {
        std::cerr << "usage: cavity source.csv output.csv min_n max_n\n";
        return 2;
    }
    const auto sources = read_layouts(argv[1]);
    std::array<Layout, max_n + 1> winners;
    int runs = 0;
    double gain = 0;
    for (int n = std::stoi(argv[3]); n <= std::stoi(argv[4]); ++n) {
        const auto& available = winners[n - 1].empty() ? sources[n - 1] : winners[n - 1];
        if (!available.empty()) {
            const double ceiling = std::ceil(std::sqrt(n));
            const double old = sources[n].empty() ? ceiling : std::min(ceiling, side(sources[n]));
            const double low_bound = std::max(side(available), std::sqrt(n));
            const double highest = old - 5e-7;
            if (highest > low_bound) {
                const std::vector<double> angles = {0, pi/4, -pi/8, pi/8, -pi/12, pi/12, -pi/6, pi/6,
                                                    -pi/24, pi/24, -5*pi/24, 5*pi/24};
                auto result = attempt(available, highest, angles);
                ++runs;
                if (!result.empty()) {
                    double lo = low_bound, hi = side(result);
                    for (int step = 0; step < 16; ++step) {
                        const double mid = (lo + hi) / 2;
                        auto better = attempt(available, mid, angles);
                        if (better.empty()) {
                            lo = mid;
                        } else {
                            hi = side(better);
                            result = std::move(better);
                        }
                    }
                    gain += (old - side(result)) / std::sqrt(n);
                    std::cout << n << ',' << std::setprecision(13) << old << ','
                              << side(result) << ',' << result.back().angle << std::endl;
                    winners[n] = std::move(result);
                    save(argv[2], winners);
                }
            }
        }
        if (n % 20 == 0 || n == std::stoi(argv[4])) {
            std::cout << "Up to " << n << ", " << runs << " tests, score gain "
                      << std::setprecision(12) << gain << std::endl;
        }
    }
    save(argv[2], winners);
}
