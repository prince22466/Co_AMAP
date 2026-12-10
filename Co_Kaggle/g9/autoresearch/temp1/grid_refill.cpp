// Rebuild the upright part of a packing while retaining its tilted tiles.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double gap = 2.e-8;
constexpr double step = 1.0 + gap;
constexpr int phases = 21;

struct Interval {
    double begin, end;
};

struct Row {
    double y;
    std::vector<Interval> forbidden;
};

bool restrict_axis(double coefficient, double constant, double radius,
                   double& lo, double& hi) {
    if (std::abs(coefficient) < 1e-14) {
        return std::abs(constant) < radius;
    }
    double a = (-radius - constant) / coefficient;
    double b = (radius - constant) / coefficient;
    if (a > b) {
        std::swap(a, b);
    }
    lo = std::max(lo, a);
    hi = std::min(hi, b);
    return lo < hi;
}

Row row_obstacles(const Layout& core, double y) {
    Row answer{y, {}};
    for (const auto& t : core) {
        const double r = t.half + 0.5 + gap;
        const double delta_y = y - t.y;
        if (std::abs(delta_y) >= r) {
            continue;
        }
        double lo = -r, hi = r;
        if (restrict_axis(t.c, t.s*delta_y, r, lo, hi) &&
            restrict_axis(-t.s, t.c*delta_y, r, lo, hi)) {
            answer.forbidden.push_back({t.x + lo, t.x + hi});
        }
    }
    std::sort(answer.forbidden.begin(), answer.forbidden.end(),
              [](Interval a, Interval b) { return a.begin < b.begin; });
    std::vector<Interval> merged;
    for (auto v : answer.forbidden) {
        if (!merged.empty() && v.begin <= merged.back().end) {
            merged.back().end = std::max(merged.back().end, v.end);
        } else {
            merged.push_back(v);
        }
    }
    answer.forbidden = std::move(merged);
    return answer;
}

int fill_row(const Row& row, double lo, double hi, Layout* out = nullptr) {
    double x = lo + 0.5;
    const double limit = hi - 0.5;
    int total = 0;
    for (const auto& interval : row.forbidden) {
        if (interval.end <= x) {
            continue;
        }
        while (x <= limit + 1e-13 && x <= interval.begin - 1e-13) {
            if (out) {
                out->push_back(tile(x, row.y, 0));
            }
            ++total;
            x += step;
        }
        if (x > limit + 1e-13) {
            break;
        }
        x = std::max(x, interval.end + 1e-13);
    }
    while (x <= limit + 1e-13) {
        if (out) {
            out->push_back(tile(x, row.y, 0));
        }
        ++total;
        x += step;
    }
    return total;
}

struct VerticalChoice {
    std::vector<std::array<Row, phases>> layers;

    explicit VerticalChoice(const Layout& core, double length) {
        const int rows = int(std::floor((length+gap)/step));
        const double spare = length - (1 + (rows-1)*step);
        for (int j = 0; j < rows; ++j) {
            std::array<Row, phases> layer;
            for (int p = 0; p < phases; ++p) {
                layer[p] = row_obstacles(core, 0.5 + j*step + spare*p/(phases-1));
            }
            layers.push_back(std::move(layer));
        }
    }

    Layout solve(double left, double right) const {
        std::array<int, phases> previous{};
        std::vector<std::array<int, phases>> before(layers.size());
        for (int i = 0; i < int(layers.size()); ++i) {
            int best = 0;
            std::array<int, phases> current;
            for (int p = 0; p < phases; ++p) {
                if (previous[p] >= previous[best]) {
                    best = p;
                }
                current[p] = previous[best] + fill_row(layers[i][p], left, right);
                before[i][p] = best;
            }
            previous = current;
        }
        int next = int(std::max_element(previous.begin(), previous.end()) - previous.begin());
        Layout result;
        for (int i = int(layers.size()) - 1; i >= 0; --i) {
            fill_row(layers[i][next], left, right, &result);
            next = before[i][next];
        }
        return result;
    }
};

Layout core_from(const Layout& donor, double threshold, bool transpose, double target,
                 double anchor_x, double anchor_y) {
    Layout fixed;
    for (const auto& t : donor) {
        const double angle = std::remainder(t.angle, pi/2.0);
        if (std::abs(angle) >= threshold) {
            fixed.push_back(transpose ? tile(t.y,t.x,-angle) : tile(t.x,t.y,angle));
        }
    }
    if (fixed.empty()) {
        return {};
    }
    const auto box = bounds(fixed);
    const double dx = target - box[2] + box[0];
    const double dy = target - box[3] + box[1];
    if (dx < -1e-11 || dy < -1e-11) {
        return {};
    }
    for (auto& t : fixed) {
        t.x += anchor_x*dx - box[0];
        t.y += anchor_y*dy - box[1];
    }
    return fixed;
}

Layout experiment(const Layout& donor, int target_n, double target, int& max_count) {
    const int k = int(std::floor(target));
    const double frac = target-k;
    for (bool transposed : {false,true}) {
        for (double fraction : {0.003,0.015,0.035}) {
            for (double ax : {0.0,0.5,1.0}) {
                for (double ay : {0.0,0.5,1.0}) {
                    auto core = core_from(donor, fraction, transposed, target, ax, ay);
                    if (core.empty() || int(core.size()) > target_n) {
                        continue;
                    }
                    const auto build = VerticalChoice(core, target);
                    auto one = build.solve(0, target);
                    max_count = std::max(max_count, int(one.size() + core.size()));
                    if (int(one.size() + core.size()) >= target_n) {
                        core.insert(core.end(),one.begin(),one.end());
                        core.resize(target_n);
                        return core;
                    }
                    for (int x = std::max(1,k/5); x < std::min(k,4*k/5+1); ++x) {
                        for (double offset : {0.0,frac/2,frac}) {
                            const double split = x+offset;
                            auto left = build.solve(0, split-gap/2);
                            auto right = build.solve(split+gap/2, target);
                            const int capacity = int(core.size()+left.size()+right.size());
                            max_count = std::max(max_count, capacity);
                            if (capacity < target_n) {
                                continue;
                            }
                            core.insert(core.end(),left.begin(),left.end());
                            core.insert(core.end(),right.begin(),right.end());
                            core.resize(target_n);
                            return core;
                        }
                    }
                }
            }
        }
    }
    return {};
}

void save(const std::string& path, const std::array<Layout,max_n+1>& winners) {
    std::ofstream out(path);
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    for (int n = 1; n <= max_n; ++n) {
        for (int j = 0; j < int(winners[n].size()); ++j) {
            const auto& t = winners[n][j];
            out << n*(n-1)/2+j << ',' << n << ',' << j << ',' << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: grid_refill baseline.csv targets.csv output.csv offset limit\n";
        return 2;
    }
    const auto bank = read_layouts(argv[1]);
    std::ifstream records(argv[2]);
    std::string line;
    std::getline(records, line);
    const int skip = std::stoi(argv[4]), limit = std::stoi(argv[5]);
    int index = 0;
    int processed = 0;
    std::array<Layout,max_n+1> improved;
    double gain = 0;
    while (std::getline(records, line) && processed < limit) {
        if (index++ < skip) {
            continue;
        }
        const int n = std::stoi(line);
        if (n < 5 || n > max_n || bank[n].empty()) {
            continue;
        }
        const double before = side(bank[n]);
        const double target = before - 0.00015;
        int max_count = 0;
        for (int donor : {n,n-1,n+1}) {
            if (donor > max_n || bank[donor].empty()) {
                continue;
            }
            auto result = experiment(bank[donor], n, target, max_count);
            if (!result.empty() && side(result) < before - 1e-7) {
                gain += (before-side(result))/std::sqrt(n);
                improved[n] = std::move(result);
                save(argv[3], improved);
                break;
            }
        }
        std::cout << n << ',' << std::setprecision(13) << before << ',' << max_count << ','
                  << (improved[n].empty() ? before : side(improved[n])) << ',' << gain << std::endl;
        ++processed;
    }
    save(argv[3], improved);
}
