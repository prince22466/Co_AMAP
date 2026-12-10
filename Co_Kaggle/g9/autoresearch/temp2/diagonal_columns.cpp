// Fill a gap between shifted upright grids with independently sliding tilted columns.
#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double pitch = 1.0 + 8e-9;
constexpr double clearance = 4e-9;
constexpr double region_padding = 1.0 + 5e-9;

struct Interval {
    double lo, hi;
};

struct AxisTile {
    double u, v, x, y;
};

Layout axis_grid(double length, double slope, double offset, int width,
                 std::array<double, 4> phases = {0, 0, 1, 1}, double bend = 0) {
    const int k = int(std::floor(length));
    const double slack = length - (1 + (k - 1) * pitch) - 2 * clearance;
    Layout result;
    for (int i = 0; i < k; ++i) {
        const double x = i - (k - 1) * 0.5;
        const double relative_x = 2 * x / std::max(1, k - 1);
        const int center = int(std::round((k - 1) * 0.5 + slope * x + offset + bend * relative_x * relative_x));
        for (int j = 0; j < k; ++j) {
            if (j >= center - width / 2 && j < center + (width + 1) / 2) {
                continue;
            }
            const int phase = j >= center ? 2 : 0;
            result.push_back(tile(0.5 + i * pitch + phases[phase] * slack + clearance,
                                  0.5 + j * pitch + phases[phase + 1] * slack + clearance, 0));
        }
    }
    return result;
}

class Columns {
    double mid, angle, c, s, wall, support;
    std::vector<AxisTile> projected;

public:
    Columns(const Layout& upright, double length, double radians)
        : mid(length / 2), angle(radians), c(std::cos(angle)), s(std::sin(angle)),
          wall(mid - (c + s) / 2 - clearance), support((1 + c + s) / 2 + clearance) {
        projected.reserve(upright.size());
        for (const auto& t : upright) {
            const double x = t.x - mid, y = t.y - mid;
            projected.push_back({c * x - s * y, s * x + c * y, x, y});
        }
        std::sort(projected.begin(), projected.end(), [](const auto& a, const auto& b) { return a.u < b.u; });
    }

    int fill(double phase, Layout* out = nullptr) const {
        int count = 0;
        std::vector<Interval> forbidden;
        double u_max = wall * (c + s);
        for (int i = int(std::ceil(-u_max / pitch - phase));
             i <= int(std::floor(u_max / pitch - phase)); ++i) {
            const double u = (i + phase) * pitch;
            const double lo = std::max((-wall - c * u) / s, (-wall + s * u) / c);
            const double hi = std::min((wall - c * u) / s, (wall + s * u) / c);
            if (lo > hi) {
                continue;
            }
            forbidden.clear();
            auto it = std::lower_bound(projected.begin(), projected.end(), u - support,
                                       [](const AxisTile& t, double value) { return t.u < value; });
            for (; it != projected.end() && it->u <= u + support; ++it) {
                const double xlo = (it->x - support - c * u) / s;
                const double xhi = (it->x + support - c * u) / s;
                const double ylo = (it->y - support + s * u) / c;
                const double yhi = (it->y + support + s * u) / c;
                const double begin = std::max({it->v - support, xlo, ylo});
                const double end = std::min({it->v + support, xhi, yhi});
                if (begin < end && end >= lo && begin <= hi) {
                    forbidden.push_back({begin, end});
                }
            }
            std::sort(forbidden.begin(), forbidden.end(), [](Interval a, Interval b) { return a.lo < b.lo; });
            double next = lo;
            const auto before = [&](double limit) {
                while (next <= hi && next < limit) {
                    if (out != nullptr) {
                        out->push_back(tile(mid + c * u + s * next, mid - s * u + c * next, -angle));
                    }
                    ++count;
                    next += pitch;
                }
            };
            for (const auto& cut : forbidden) {
                before(cut.lo - clearance);
                next = std::max(next, cut.hi + clearance);
            }
            before(hi + clearance);
        }
        return count;
    }
};

struct Best {
    int count = 0;
    int width = 0;
    double degrees = 0;
    Layout pose;
};

Layout restore_grid(const Layout& tilted, const Layout& full_grid) {
    std::vector<Edges> graph(tilted.size());
    for (int i = 0; i < int(tilted.size()); ++i) {
        auto& edges = graph[i];
        for (int j = 0; j < int(full_grid.size()); ++j) {
            if (conflict(tilted[i], full_grid[j])) {
                if (edges.count == int(edges.indexes.size())) {
                    throw std::runtime_error("Unexpected number of upright neighbors for a tilted tile");
                }
                edges.indexes[edges.count++] = j;
            }
        }
    }
    Matching matching(graph, int(full_grid.size()));
    matching.solve(int(tilted.size() + full_grid.size()));
    return matching.independent_set(tilted, full_grid);
}

Best search(double length, int n, bool restore) {
    Best best;
    for (const double slope : {-1.25, -1.0, -0.8}) {
        for (const int offset : {-2, -1, 0, 1, 2}) {
            const auto full_grid = axis_grid(length, slope, offset, 0);
            for (int width = 1; width <= 7; ++width) {
                const auto grid = axis_grid(length, slope, offset, width);
                for (const double degrees : {24.0, 27.0, 31.0, 34.0, 37.0, 40.0, 41.5, 43.0, 44.25, 45.0}) {
                    const Columns columns(grid, length, degrees * pi / 180);
                    for (int p = 0; p < 8; ++p) {
                        const double phase = p / 8.0;
                        const int count = int(grid.size()) + columns.fill(phase);
                        if (count > best.count) {
                            best = {count, width, degrees, grid};
                            columns.fill(phase, &best.pose);
                        }
                        if (restore && count >= n - 2) {
                            Layout tilted;
                            columns.fill(phase, &tilted);
                            auto combined = restore_grid(tilted, full_grid);
                            if (int(combined.size()) > best.count) {
                                best = {int(combined.size()), width, degrees, std::move(combined)};
                            }
                        }
                    }
                }
            }
        }
    }
    return best;
}

using Mask = std::bitset<1024>;

struct StackChoice {
    Mask blocked;
    double v = 0;
    int count = 0;
};

struct ColumnFrame {
    double length, angle, c, s, wall, support;

    ColumnFrame(double side, double radians)
        : length(side), angle(radians), c(std::cos(angle)), s(std::sin(angle)),
          wall(side / 2 - (c + s) / 2 - clearance), support((1 + c + s) / 2 + clearance) {}

    Tile position(double u, double v) const {
        return tile(length / 2 + c * u + s * v, length / 2 - s * u + c * v, -angle);
    }

    Interval bounds(double u) const {
        return {std::max((-wall - c * u) / s, (-wall + s * u) / c),
                std::min((wall - c * u) / s, (wall + s * u) / c)};
    }
};

std::vector<StackChoice> stack_choices(const Layout& upright, const std::vector<double>& projections,
                                       const ColumnFrame& frame, double u, double offset) {
    std::vector<int> nearby;
    for (int j = 0; j < int(projections.size()); ++j) {
        if (std::abs(projections[j] - u) < frame.support) {
            nearby.push_back(j);
        }
    }
    const auto walls = frame.bounds(u);
    const double center = (offset - (frame.c - frame.s) * u) / (frame.c + frame.s);
    std::vector<StackChoice> choices;
    std::unordered_map<Mask, int> by_mask;
    for (int count = 1; count <= 8; ++count) {
        const double half = (count - 1) * pitch / 2;
        const double lo = std::max(walls.lo, center - half - 1.6);
        const double hi = std::min(walls.hi - 2 * half, center - half + 1.6);
        if (lo > hi) {
            continue;
        }
        const int steps = std::max(1, int(std::ceil((hi - lo) / 0.125)));
        for (int step = 0; step <= steps; ++step) {
            const double v = lo + (hi - lo) * step / steps;
            Mask blocked;
            for (int row = 0; row < count; ++row) {
                const auto t = frame.position(u, v + row * pitch);
                for (const int j : nearby) {
                    if (conflict(t, upright[j])) {
                        blocked.set(j);
                    }
                }
            }
            const auto [it, inserted] = by_mask.try_emplace(blocked, int(choices.size()));
            if (inserted) {
                choices.push_back({blocked, v, count});
            } else if (count > choices[it->second].count) {
                choices[it->second] = {blocked, v, count};
            }
        }
    }
    const auto fitness = [](const StackChoice& stack) { return stack.count - 0.64 * stack.blocked.count(); };
    std::stable_sort(choices.begin(), choices.end(), [&](const StackChoice& a, const StackChoice& b) {
        return fitness(a) > fitness(b);
    });
    if (choices.size() > 32) {
        choices.resize(32);
    }
    choices.emplace_back();
    return choices;
}

struct State {
    Mask active;
    int score = 0;
    int parent = 0;
    int choice = 0;
};

Best pack_stacks(const Layout& upright, double length, double degrees, double phase, int offset) {
    const ColumnFrame frame(length, degrees * pi / 180);
    std::vector<double> projections;
    for (const auto& t : upright) {
        projections.push_back(frame.c * (t.x - length / 2) - frame.s * (t.y - length / 2));
    }
    const double umax = frame.wall * (frame.c + frame.s);
    std::vector<double> columns;
    std::vector<std::vector<StackChoice>> choices;
    std::vector<std::vector<State>> layers(1, {State{}});
    for (int i = int(std::ceil(-umax / pitch - phase)); i <= int(std::floor(umax / pitch - phase)); ++i) {
        const double u = (i + phase) * pitch;
        columns.push_back(u);
        choices.push_back(stack_choices(upright, projections, frame, u, offset));
        Mask survives;
        for (int j = 0; j < int(projections.size()); ++j) {
            if (projections[j] + frame.support >= u + pitch) {
                survives.set(j);
            }
        }

        const auto& prior = layers.back();
        std::vector<State> next;
        std::unordered_map<Mask, int> by_active;
        for (int prev = 0; prev < int(prior.size()); ++prev) {
            for (int opt = 0; opt < int(choices.back().size()); ++opt) {
                const auto& stack = choices.back()[opt];
                const Mask active = (prior[prev].active | stack.blocked) & survives;
                const int score = prior[prev].score + stack.count - int((stack.blocked & ~prior[prev].active).count());
                const auto [it, inserted] = by_active.try_emplace(active, int(next.size()));
                if (inserted) {
                    next.push_back({active, score, prev, opt});
                } else if (score > next[it->second].score) {
                    next[it->second] = {active, score, prev, opt};
                }
            }
        }
        const auto priority = [](const State& state) { return state.score + 0.3 * state.active.count(); };
        std::stable_sort(next.begin(), next.end(), [&](const State& a, const State& b) {
            return priority(a) > priority(b);
        });
        if (next.size() > 64) {
            next.resize(64);
        }
        layers.push_back(std::move(next));
    }

    const auto& terminal = layers.back();
    auto best = std::max_element(terminal.begin(), terminal.end(), [](const State& a, const State& b) {
        return a.score < b.score;
    });
    Best result{int(upright.size()) + best->score, 0, degrees, {}};
    Mask blocked;
    int index = int(best - terminal.begin());
    for (int col = int(columns.size()) - 1; col >= 0; --col) {
        const auto& state = layers[col + 1][index];
        const auto& stack = choices[col][state.choice];
        blocked |= stack.blocked;
        for (int row = 0; row < stack.count; ++row) {
            result.pose.push_back(frame.position(columns[col], stack.v + row * pitch));
        }
        index = state.parent;
    }
    for (int j = 0; j < int(upright.size()); ++j) {
        if (!blocked.test(j)) {
            result.pose.push_back(upright[j]);
        }
    }
    if (int(result.pose.size()) != result.count) {
        throw std::runtime_error("Stack reconstruction produced a different capacity");
    }
    return result;
}

Best search_stacks(double length, double hint) {
    Best best;
    for (const int offset : {-2, -1, 0, 1, 2}) {
        const auto grid = axis_grid(length, -1, offset, 0);
        for (const double delta : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
            for (const double phase : {0.0, 0.25, 0.5, 0.75}) {
                auto result = pack_stacks(grid, length, hint + delta, phase, offset);
                if (result.count > best.count) {
                    best = std::move(result);
                }
            }
        }
    }
    return best;
}

Best search_fine(double length, int n, double hint, int samples = 48000, bool stop_at_full = false) {
    auto best = search(length, n, false);
    std::mt19937 rng(62401u + n);
    std::uniform_real_distribution<double> unit(0, 1);
    for (int sample = 0; sample < samples && (!stop_at_full || best.count < n); ++sample) {
        const double slope = -0.55 - 1.0 * unit(rng);
        const double offset = 8 * unit(rng) - 4;
        const int width = 1 + int(unit(rng) * (sample % 3 == 0 ? 7 : 4));
        auto phases = std::array<double, 4>{0, 0, 1, 1};
        if (sample % 2 == 0) {
            const int axis = int(4 * unit(rng));
            phases[axis] += (axis < 2 ? 0.6 : -0.6) * unit(rng);
        }
        const double degrees = hint + 9 * (unit(rng) - 0.5);
        const double phase = unit(rng);
        const auto grid = axis_grid(length, slope, offset, width, phases);
        const Columns columns(grid, length, degrees * pi / 180);
        const int count = int(grid.size()) + columns.fill(phase);
        if (count > best.count) {
            best = {count, width, degrees, grid};
            columns.fill(phase, &best.pose);
        }
    }
    return best;
}

bool clip(Interval& interval, double coefficient, double constant, double radius) {
    if (std::abs(coefficient) < 1e-14) {
        return std::abs(constant) <= radius;
    }
    const double a = (-radius - constant) / coefficient;
    const double b = (radius - constant) / coefficient;
    interval.lo = std::max(interval.lo, std::min(a, b));
    interval.hi = std::min(interval.hi, std::max(a, b));
    return interval.lo <= interval.hi;
}

struct ColumnObstacle {
    double u, v, c, s, support;
};

class SlidingColumns {
    double mid, angle, c, s, wall;
    Interval section_x, section_y;
    std::vector<ColumnObstacle> obstacles;

    int fill_column(double u, bool reverse, Layout* out = nullptr) const {
        Interval allowed{-2 * mid, 2 * mid};
        if (!clip(allowed, s, c * u, wall) || !clip(allowed, c, -s * u, wall)) {
            return 0;
        }
        const double midpoint_x = (section_x.lo + section_x.hi) / 2;
        const double midpoint_y = (section_y.lo + section_y.hi) / 2;
        if (!clip(allowed, s, c * u - midpoint_x, (section_x.hi - section_x.lo) / 2) ||
            !clip(allowed, c, -s * u - midpoint_y, (section_y.hi - section_y.lo) / 2)) {
            return 0;
        }
        std::vector<Interval> forbidden;
        auto it = std::lower_bound(obstacles.begin(), obstacles.end(), u - distance_limit,
                                   [](const ColumnObstacle& a, double v) { return a.u < v; });
        for (; it != obstacles.end() && it->u <= u + distance_limit; ++it) {
            const double du = u - it->u;
            if (std::abs(du) >= it->support) {
                continue;
            }
            Interval block{-it->support, it->support};
            if (clip(block, it->s, it->c * du, it->support) &&
                clip(block, it->c, -it->s * du, it->support)) {
                block.lo += it->v;
                block.hi += it->v;
                if (block.hi >= allowed.lo && block.lo <= allowed.hi) {
                    forbidden.push_back(reverse ? Interval{-block.hi, -block.lo} : block);
                }
            }
        }
        if (reverse) {
            allowed = {-allowed.hi, -allowed.lo};
        }
        std::sort(forbidden.begin(), forbidden.end(), [](auto a, auto b) { return a.lo < b.lo; });
        int count = 0;
        double next = allowed.lo;
        const auto place_before = [&](double limit) {
            while (next <= allowed.hi && next < limit) {
                if (out != nullptr) {
                    const double v = reverse ? -next : next;
                    out->push_back(tile(mid + c * u + s * v, mid - s * u + c * v, -angle));
                }
                ++count;
                next += pitch;
            }
        };
        for (const auto block : forbidden) {
            place_before(block.lo - clearance);
            next = std::max(next, block.hi + clearance);
        }
        place_before(allowed.hi + clearance);
        return count;
    }

public:
    SlidingColumns(const Layout& fixed, double length, double radians, Interval horizontal = {0, 1000},
                   Interval vertical = {0, 1000})
        : mid(length / 2), angle(radians), c(std::cos(angle)), s(std::sin(angle)),
          wall(mid - (std::abs(c) + std::abs(s)) / 2 - clearance),
          section_x{std::max(0.0, horizontal.lo) - mid, std::min(length, horizontal.hi) - mid},
          section_y{std::max(0.0, vertical.lo) - mid, std::min(length, vertical.hi) - mid} {
        for (const auto& t : fixed) {
            const double x = t.x - mid, y = t.y - mid;
            const double rc = t.c * c - t.s * s, rs = t.s * c + t.c * s;
            obstacles.push_back({c * x - s * y, s * x + c * y, rc, rs,
                                 (1 + std::abs(rc) + std::abs(rs)) / 2 + clearance});
        }
        std::sort(obstacles.begin(), obstacles.end(), [](const auto& a, const auto& b) { return a.u < b.u; });
    }

    Layout fill(int phases, bool reverse, std::mt19937& rng, const Layout& anchors = {}) const {
        const double edge = wall * (std::abs(c) + std::abs(s));
        const double step = pitch / phases;
        const double shift = std::uniform_real_distribution<double>(0, step)(rng);
        std::vector<double> positions;
        for (double u = -edge + shift; u <= edge; u += step) {
            positions.push_back(u);
        }
        for (double u = -edge; u <= edge; u += pitch) {
            positions.push_back(u);
            positions.push_back(-u);
        }
        for (const auto& t : anchors) {
            const double u = c * (t.x - mid) - s * (t.y - mid);
            if (std::abs(u) <= edge + 1e-12) positions.push_back(u);
        }
        std::sort(positions.begin(), positions.end());
        if (!anchors.empty()) {
            positions.erase(std::unique(positions.begin(), positions.end(), [](double a, double b) {
                return std::abs(a - b) < 1e-11;
            }), positions.end());
        }

        struct State {
            int count = 0;
            unsigned long long preference = 0;
            int previous = 0;
            bool used = false;
        };
        std::vector<State> best(positions.size() + 1);
        int available = 0;
        for (int i = 0; i < int(positions.size()); ++i) {
            while (available < i && positions[available] <= positions[i] - pitch + 1e-12) {
                ++available;
            }
            const int count = fill_column(positions[i], reverse);
            State next{best[available].count + count, best[available].preference + rng(), available, true};
            if (count > 0 && std::tie(next.count, next.preference) > std::tie(best[i].count, best[i].preference)) {
                best[i + 1] = next;
            } else {
                best[i + 1] = {best[i].count, best[i].preference, i, false};
            }
        }
        Layout result;
        for (int end = int(positions.size()); end > 0; end = best[end].previous) {
            if (best[end].used) {
                fill_column(positions[end - 1], reverse, &result);
            }
        }
        return result;
    }
};

Best search_sliding(double length, int n, double hint, bool warm_seed = false) {
    auto best = search_fine(length, n, hint, warm_seed ? 12000 : 48000, warm_seed);
    std::mt19937 rng(93581u + n);
    std::uniform_real_distribution<double> unit(0, 1);
    for (int sample = 0; sample < 180 && best.count < n; ++sample) {
        const int width = sample % 5 + 1;
        const double degrees = sample == 0 ? best.degrees : hint + 12 * (unit(rng) - 0.5);
        const double radians = degrees * pi / 180;
        auto upright = axis_grid(length, -1.5 + unit(rng), 8 * unit(rng) - 4, width);
        Layout tilted;
        if (sample == 0) {
            upright.clear();
            for (const auto& t : best.pose) {
                (t.angle == 0 ? upright : tilted).push_back(t);
            }
        }
        for (int round = 0; round < 4; ++round) {
            const bool reverse = rng() % 2 == 0;
            const int resolution = sample < 20 ? 40 : 16;
            auto refill = SlidingColumns(upright, length, radians).fill(resolution, reverse, rng);
            if (refill.size() >= tilted.size() || round == 2) {
                tilted = std::move(refill);
            }
            auto rows = SlidingColumns(tilted, length, 0).fill(resolution, !reverse, rng);
            if (rows.size() >= upright.size() || round == 2) {
                upright = std::move(rows);
            }
            const int count = int(upright.size() + tilted.size());
            if (count > best.count) {
                best = {count, width, degrees, upright};
                best.pose.insert(best.pose.end(), tilted.begin(), tilted.end());
                if (count >= n) {
                    break;
                }
            }
        }
    }
    return best;
}

Best search_endcaps(const Layout& seed, double length, int n, double hint) {
    Best best{int(seed.size()), 0, hint, seed};
    std::mt19937 rng(438211u + n);
    for (bool flip_x : {false, true}) for (bool flip_y : {false, true}) {
        Layout oriented;
        for (const auto& t : seed) {
            oriented.push_back(tile(flip_x ? length - t.x : t.x, flip_y ? length - t.y : t.y,
                                    flip_x == flip_y ? t.angle : -t.angle));
        }
        for (double width : {3.4, 4.5, 5.6, 6.7, 7.8}) for (double height : {3.4, 4.5, 5.6, 6.7, 7.8}) {
            Layout fixed, upright_start, tilted_start;
            for (const auto& t : oriented) {
                if (t.x >= width || t.y >= height) {
                    fixed.push_back(t);
                } else {
                    (t.angle == 0 ? upright_start : tilted_start).push_back(t);
                }
            }
            if (tilted_start.empty()) continue;

            const auto fill = [&](const Layout& kept, double angle, bool reverse) {
                auto obstacles = fixed;
                obstacles.insert(obstacles.end(), kept.begin(), kept.end());
                return SlidingColumns(obstacles, length, angle, {0, width + 0.4}, {0, height + 0.4})
                    .fill(24, reverse, rng);
            };
            for (double degrees : {hint, -hint, hint - 5, 5 - hint, 45.0, -45.0, 18.0, -18.0}) {
                for (bool reverse : {false, true}) {
                    auto tilted = fill(upright_start, degrees * pi / 180, reverse);
                    auto upright = fill(tilted, 0, !reverse);
                    auto amended = fill(upright, degrees * pi / 180, reverse);
                    if (amended.size() > tilted.size()) tilted = std::move(amended);
                    const int count = int(fixed.size() + upright.size() + tilted.size());
                    if (count > best.count) {
                        best = {count, int(width), degrees, fixed};
                        best.pose.insert(best.pose.end(), upright.begin(), upright.end());
                        best.pose.insert(best.pose.end(), tilted.begin(), tilted.end());
                        if (count >= n) return best;
                    }
                }
            }
        }
    }
    return best;
}

Layout v_grid(double length, double apex_x, double apex_y, double slope, int width) {
    const int k = int(std::floor(length));
    const double slack = length - (1 + (k - 1) * pitch) - 2 * clearance;
    Layout result;
    for (int i = 0; i < k; ++i) {
        const int center = int(std::round(apex_y + slope * std::abs(i - apex_x)));
        for (int j = 0; j < k; ++j) {
            const bool above = j >= center + (width + 1) / 2;
            const bool below = j < center - width / 2;
            if (above || below) {
                const double x_phase = above ? (i < apex_x ? 0 : 1) : 0.5;
                const double y_phase = above ? 1 : 0;
                result.push_back(tile(0.5 + i * pitch + x_phase * slack + clearance,
                                      0.5 + j * pitch + y_phase * slack + clearance, 0));
            }
        }
    }
    return result;
}

Best search_v(double length, int n, double hint) {
    Best best;
    const int k = int(std::floor(length));
    std::mt19937 rng(114139u + n);
    std::uniform_real_distribution<double> unit(0, 1);
    for (int sample = 0; sample < 480; ++sample) {
        const double apex_x = (0.25 + 0.50 * unit(rng)) * (k - 1);
        const double apex_y = (0.06 + 0.48 * unit(rng)) * (k - 1);
        const double slope = 0.38 + 0.86 * unit(rng);
        const int width = 2 + sample % 5;
        const double degrees = hint + 14 * (unit(rng) - 0.5);
        const double radians = degrees * pi / 180;
        const double seam = apex_x + 0.5 + 2.8 * (unit(rng) - 0.5);
        const double blend = 0.35 + 1.4 * unit(rng);
        const Interval left{0, seam + blend}, right{seam - blend, length};
        const bool right_first = sample % 2 == 0;
        auto upright = v_grid(length, apex_x, apex_y, slope, width);
        auto tilted = SlidingColumns(upright, length, right_first ? -radians : radians,
                                     right_first ? right : left).fill(10, right_first, rng);
        auto fixed = upright;
        fixed.insert(fixed.end(), tilted.begin(), tilted.end());
        auto other = SlidingColumns(fixed, length, right_first ? radians : -radians,
                                    right_first ? left : right).fill(10, !right_first, rng);
        tilted.insert(tilted.end(), other.begin(), other.end());
        if (int(upright.size() + tilted.size()) >= best.count - 4) {
            auto refill = SlidingColumns(tilted, length, 0).fill(20, right_first, rng);
            if (refill.size() >= upright.size()) {
                upright = std::move(refill);
            }
        }
        const int count = int(upright.size() + tilted.size());
        if (count > best.count) {
            best = {count, width, degrees, std::move(upright)};
            best.pose.insert(best.pose.end(), tilted.begin(), tilted.end());
        }
    }
    return best;
}

Layout transpose(Layout pose) {
    for (auto& t : pose) {
        t = tile(t.y, t.x, -t.angle);
    }
    return pose;
}

struct Region {
    Interval x, y;
};

bool contained(const Tile& t, const Region& box) {
    return t.x - t.half >= box.x.lo - 1e-12 && t.x + t.half <= box.x.hi + 1e-12 &&
           t.y - t.half >= box.y.lo - 1e-12 && t.y + t.half <= box.y.hi + 1e-12;
}

bool is_upright(const Tile& t) {
    return std::abs(std::remainder(t.angle, pi / 2)) <= 1e-5;
}

bool overlaps_after_padding(Tile a, Tile b) {
    a.x *= region_padding;
    a.y *= region_padding;
    b.x *= region_padding;
    b.y *= region_padding;
    return conflict(a, b);
}

Layout retain(const Layout& pose, const Region& box, const Layout& obstacles) {
    Layout kept;
    for (const auto& t : pose) {
        if (contained(t, box) && std::none_of(obstacles.begin(), obstacles.end(), [&](const auto& old) {
            return overlaps_after_padding(t, old);
        })) kept.push_back(t);
    }
    return kept;
}

Layout region_columns(const Layout& fixed, const Layout& anchors, const Region& box, double length,
                      double radians, std::mt19937& rng, int phases) {
    const double extent = (std::abs(std::cos(radians)) + std::abs(std::sin(radians))) / 2 + clearance;
    if (box.x.hi - box.x.lo <= 2 * extent || box.y.hi - box.y.lo <= 2 * extent) return {};
    return SlidingColumns(fixed, length, radians,
                          {box.x.lo + extent, box.x.hi - extent}, {box.y.lo + extent, box.y.hi - extent})
        .fill(phases, rng() % 2, rng, anchors);
}

Layout upright_region(const Layout& tilted, const Layout& original, const Region& box, double length,
                      std::mt19937& rng, int phases) {
    auto kept = retain(original, box, tilted);
    auto a = region_columns(tilted, kept, box, length, 0, rng, phases);
    auto b = transpose(region_columns(transpose(tilted), transpose(kept), {box.y, box.x}, length, 0, rng, phases));
    if (b.size() > a.size()) a = std::move(b);
    return a.size() >= kept.size() ? std::move(a) : std::move(kept);
}

std::vector<double> seams(const Layout& original, double length, bool vertical) {
    std::vector<std::pair<int, double>> ranked;
    const auto rank = [&](double space) {
        if (space < 0.17 * length || space > 0.84 * length) return;
        int cross = 0;
        for (const auto& t : original) {
            const double p = vertical ? t.x : t.y;
            cross += std::abs(p - space) < t.half - 1e-9;
        }
        ranked.emplace_back(cross, space);
    };
    for (double space = 0.17 * length; space < 0.84 * length; space += 0.14) rank(space);
    for (const auto& t : original) {
        const double center = vertical ? t.x : t.y;
        rank(center - t.half);
        rank(center + t.half);
    }
    std::sort(ranked.begin(), ranked.end());
    std::vector<double> best;
    for (const auto& entry : ranked) {
        const double space = entry.second;
        if (std::none_of(best.begin(), best.end(), [&](double old) { return std::abs(space - old) < 0.78; })) {
            best.push_back(space);
            if (best.size() == 12) break;
        }
    }
    if (best.empty()) best.push_back(length / 2);
    return best;
}

Layout tiled_regions(const Layout& tilted, const Layout& base, const std::vector<Region>& blocks,
                     double length, std::mt19937& rng, bool keep_crossings) {
    Layout whole;
    auto obstacles = tilted;
    if (keep_crossings) {
        for (const auto& t : base) {
            if (std::none_of(blocks.begin(), blocks.end(), [&](const Region& box) { return contained(t, box); }) &&
                std::none_of(tilted.begin(), tilted.end(), [&](const Tile& other) { return overlaps_after_padding(t, other); })) {
                obstacles.push_back(t);
                whole.push_back(t);
            }
        }
    }
    for (const auto& block : blocks) {
        auto patch = upright_region(obstacles, base, block, length, rng, 18);
        whole.insert(whole.end(), patch.begin(), patch.end());
    }
    return whole;
}

Layout wall_anchored(const Layout& seed, double length, bool far_wall, std::mt19937& rng) {
    auto pose = seed;
    const auto global = bounds(pose);
    for (auto& t : pose) {
        t.x -= global[0];
        t.y -= global[1];
    }
    const double width = global[2] - global[0], height = global[3] - global[1];
    const int count = int(pose.size());
    std::vector<int> parent(count);
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](int i) {
        while (parent[i] != i) i = parent[i];
        return i;
    };
    for (int i = 0; i < count; ++i) if (!is_upright(pose[i])) {
        for (int j = 0; j < i; ++j) if (!is_upright(pose[j])) {
            auto a = pose[i], b = pose[j];
            a.x *= 0.9998;
            a.y *= 0.9998;
            b.x *= 0.9998;
            b.y *= 0.9998;
            if (conflict(a, b)) parent[root(i)] = root(j);
        }
    }
    std::vector<Borders> limits(count, {1e100, 1e100, -1e100, -1e100});
    for (int i = 0; i < count; ++i) {
        const auto& t = pose[i];
        auto& b = limits[root(i)];
        b[0] = std::min(b[0], t.x - t.half);
        b[1] = std::min(b[1], t.y - t.half);
        b[2] = std::max(b[2], t.x + t.half);
        b[3] = std::max(b[3], t.y + t.half);
    }
    const auto shift_cluster = [&](double low, double high) {
        const double left = -low, right = length - high;
        if (right >= left) return std::clamp(0.0, left, right);
        return far_wall ? right : left;
    };
    const auto wall_shift = [&](double center, double span) {
        const double near_phase = std::abs(std::remainder(center - 0.5, 1.0));
        const double far_phase = std::abs(std::remainder(center - span + 0.5, 1.0));
        return far_phase + 1e-6 < near_phase ? std::min(0.0, length - span) : 0;
    };
    for (int i = 0; i < count; ++i) {
        auto& t = pose[i];
        const auto& box = limits[root(i)];
        const double dx = is_upright(t) ? wall_shift(t.x, width) : shift_cluster(box[0], box[2]);
        const double dy = is_upright(t) ? wall_shift(t.y, height) : shift_cluster(box[1], box[3]);
        t.x = std::clamp(t.x + dx, t.half, length - t.half);
        t.y = std::clamp(t.y + dy, t.half, length - t.half);
    }

    std::vector<std::vector<int>> graph(count);
    std::vector<int> degree(count);
    for (int i = 0; i < count; ++i) for (int j = 0; j < i; ++j) {
        if (overlaps_after_padding(pose[i], pose[j])) {
            graph[i].push_back(j);
            graph[j].push_back(i);
            ++degree[i];
            ++degree[j];
        }
    }
    std::vector<unsigned int> tie(count);
    for (auto& t : tie) t = rng();
    while (true) {
        int remove = -1;
        for (int i = 0; i < count; ++i) if (degree[i] > 0) {
            if (remove < 0 || std::tie(degree[i], tie[i]) > std::tie(degree[remove], tie[remove])) remove = i;
        }
        if (remove < 0) break;
        degree[remove] = -1;
        for (int neighbor : graph[remove]) if (degree[neighbor] > 0) --degree[neighbor];
    }
    Layout result;
    for (int i = 0; i < count; ++i) if (degree[i] == 0) result.push_back(pose[i]);
    return result;
}

Best search_regions(const Layout& seed, double length, int n, double hint, int repetitions, std::uint32_t salt,
                    bool anchored = false) {
    const auto box = bounds(seed);
    const Region entire{{0, length}, {0, length}};
    std::mt19937 rng(salt + n);
    Layout centered;
    for (auto t : seed) {
        t.x += (length - box[0] - box[2]) / 2;
        t.y += (length - box[1] - box[3]) / 2;
        if (contained(t, entire)) centered.push_back(t);
    }
    if (anchored) {
        for (bool far : {false, true}) {
            auto candidate = wall_anchored(seed, length, far, rng);
            if (candidate.size() > centered.size()) centered = std::move(candidate);
        }
    }
    Best best{int(centered.size()), 0, hint, centered};
    Layout axis, rotate;
    for (const auto& t : centered) {
        (is_upright(t) ? axis : rotate).push_back(t);
    }
    auto keep_axis = axis;
    auto keep_rotate = rotate;
    const auto cuts_x = seams(axis, length, true), cuts_y = seams(axis, length, false);
    std::uniform_real_distribution<double> unit(0, 1);
    const auto compare = [&](const Layout& a, const Layout& b, int blocks, double degrees) {
        const int count = int(a.size() + b.size());
        if (count > best.count) {
            best = {count, blocks, degrees, a};
            best.pose.insert(best.pose.end(), b.begin(), b.end());
            keep_axis = a;
            keep_rotate = b;
        }
    };

    for (int attempt = 0; attempt < repetitions && best.count < n; ++attempt) {
        const double x = cuts_x[rng() % cuts_x.size()], y = cuts_y[rng() % cuts_y.size()];
        const Region left{{0, x}, {0, length}}, right{{x, length}, {0, length}};
        const Region bottom{{0, length}, {0, y}}, top{{0, length}, {y, length}};
        std::vector<Region> blocks;
        switch (attempt % 6) {
        case 0: blocks = {entire}; break;
        case 1: blocks = {left, right}; break;
        case 2: blocks = {bottom, top}; break;
        case 3: blocks = {left, {right.x, bottom.y}, {right.x, top.y}}; break;
        case 4: blocks = {bottom, {left.x, top.y}, {right.x, top.y}}; break;
        default: blocks = {{left.x, bottom.y}, {left.x, top.y}, {right.x, bottom.y}, {right.x, top.y}}; break;
        }
        const Layout& starting_axis = attempt % 4 == 0 ? axis : keep_axis;
        const Layout starting_rotate = attempt % 4 == 0 ? rotate : keep_rotate;
        auto upright = tiled_regions(starting_rotate, starting_axis, blocks, length, rng, anchored);
        compare(upright, starting_rotate, int(blocks.size()), hint);
        if (best.count >= n) break;

        const double angle = (hint + 8 * (unit(rng) - 0.5)) * pi / 180;
        Layout rotated;
        if (anchored && attempt % 3 == 1 && !starting_rotate.empty()) {
            const auto& seed_tile = starting_rotate[rng() % starting_rotate.size()];
            const double radius = 2.6 + 3.2 * unit(rng);
            const Region patch{{std::max(0.0, seed_tile.x - radius), std::min(length, seed_tile.x + radius)},
                               {std::max(0.0, seed_tile.y - radius), std::min(length, seed_tile.y + radius)}};
            auto fixed = upright;
            for (const auto& t : starting_rotate) {
                if (!contained(t, patch)) {
                    rotated.push_back(t);
                    fixed.push_back(t);
                }
            }
            auto fill = region_columns(fixed, starting_rotate, patch, length, angle, rng, 25);
            rotated.insert(rotated.end(), fill.begin(), fill.end());
        } else if (attempt % 3 == 0) {
            rotated = region_columns(upright, starting_rotate, entire, length, angle, rng, 18);
        } else {
            const Region& first = attempt % 2 == 0 ? left : bottom;
            const Region& second = attempt % 2 == 0 ? right : top;
            rotated = region_columns(upright, starting_rotate, first, length, angle, rng, 18);
            auto other = region_columns(upright, starting_rotate, second, length,
                                        attempt % 5 == 0 ? -angle : angle, rng, 18);
            rotated.insert(rotated.end(), other.begin(), other.end());
        }
        compare(upright, rotated, int(blocks.size()), angle * 180 / pi);
        auto refill = tiled_regions(rotated, upright, blocks, length, rng, anchored);
        compare(refill, rotated, int(blocks.size()), angle * 180 / pi);
    }
    return best;
}

double strip_angle(double width, int stack) {
    return std::atan(1.0 / stack) + std::acos(width / std::hypot(stack, 1.0));
}

Best search_arms(double length, int n) {
    Best best;
    const int k = int(std::floor(length));
    if (k < 3) {
        return search(length, n, false);
    }
    const int widest = std::min(k, 13);
    std::mt19937 rng(51517u + n);
    std::uniform_real_distribution<double> unit(0, 1);
    for (int sample = 0; sample < 480; ++sample) {
        const int stack_x = 3 + int(rng() % (widest - 2));
        const int stack_y = 3 + int(rng() % (widest - 2));
        const int width = k + 1 - stack_x, height = k + 1 - stack_y;
        const int notch = sample % 5;
        Layout upright;
        for (int i = 0; i < width; ++i) {
            for (int j = 0; j < height; ++j) {
                if (width - 1 - i + height - 1 - j >= notch) {
                    upright.push_back(tile(0.5 + i * pitch + clearance, 0.5 + j * pitch + clearance, 0));
                }
            }
        }
        const double x_edge = width + (width - 1) * (pitch - 1) + clearance;
        const double y_edge = height + (height - 1) * (pitch - 1) + clearance;
        const double theta_x = strip_angle(length - x_edge, stack_x) + 0.15 * (unit(rng) - 0.3);
        const double theta_y = strip_angle(length - y_edge, stack_y) + 0.15 * (unit(rng) - 0.3);
        const double angle_x = (rng() % 2 == 0 ? 1 : -1) * (pi / 2 - theta_x);
        const double angle_y = (rng() % 2 == 0 ? 1 : -1) * (pi / 2 - theta_y);
        auto tilted = SlidingColumns(upright, length, angle_x, {x_edge - 0.2, length}).fill(12, true, rng);
        auto fixed = upright;
        fixed.insert(fixed.end(), tilted.begin(), tilted.end());
        auto other = transpose(SlidingColumns(transpose(fixed), length, angle_y,
                                                {y_edge - 0.2, length}).fill(12, false, rng));
        tilted.insert(tilted.end(), other.begin(), other.end());
        if (int(upright.size() + tilted.size()) >= best.count - 6) {
            auto refill = SlidingColumns(tilted, length, 0).fill(24, false, rng);
            if (refill.size() >= upright.size()) {
                upright = std::move(refill);
            }
        }
        const int count = int(upright.size() + tilted.size());
        if (count > best.count) {
            best = {count, std::max(stack_x, stack_y), theta_x * 180 / pi, std::move(upright)};
            best.pose.insert(best.pose.end(), tilted.begin(), tilted.end());
        }
    }
    return best;
}

struct Variant {
    double length, degrees, bend, slope, offset;
    int capacity, width;
    Layout pose;
};

void survey_variants(int n, double old, double hint, const std::filesystem::path& output,
                     std::ostream& sweeps, std::ostream& seeds) {
    std::mt19937 rng(838241u + n);
    std::uniform_real_distribution<double> unit(0, 1);
    std::map<std::tuple<int, int, int, int>, Variant> variants;
    for (double allowance : {0.005, 0.013, 0.021, 0.030, 0.042, 0.057, 0.075}) {
        const double length = std::min(old + allowance, std::floor(old) + 1 - 4e-7);
        int maximum = 0;
        int complete = 0;
        for (int sample = 0; sample < 5200; ++sample) {
            const double degrees = hint + 14 * (unit(rng) - 0.5);
            const double slope = -0.66 - 0.72 * unit(rng);
            const double offset = 6 * (unit(rng) - 0.5);
            const double bend = sample % 4 == 0 ? 0 : 3.2 * (unit(rng) - 0.5);
            const int width = 1 + sample % 5;
            const double phase = unit(rng);
            const auto grid_phases = sample % 3 == 0 ? std::array<double, 4>{0, 0, 1, 1}
                : std::array<double, 4>{0.24 * unit(rng), 0.24 * unit(rng), 1 - 0.24 * unit(rng), 1 - 0.24 * unit(rng)};
            auto grid = axis_grid(length, slope, offset, width, grid_phases, bend);
            const Columns columns(grid, length, degrees * pi / 180);
            const int tilted = columns.fill(phase);
            const int capacity = int(grid.size()) + tilted;
            maximum = std::max(maximum, capacity);
            if (capacity < n) continue;
            ++complete;
            const auto key = std::make_tuple(width, int(std::round(2 * degrees)), tilted / 4,
                                             int(std::round(1.5 * bend)));
            const auto saved = variants.find(key);
            columns.fill(phase, &grid);
            grid.resize(n);
            const double occupied = side(grid);
            if (saved == variants.end() || occupied < saved->second.length - clearance) {
                variants.insert_or_assign(key, Variant{occupied, degrees, bend, slope, offset, capacity, width,
                                                       std::move(grid)});
            }
        }
        sweeps << n << ',' << length << ',' << maximum << ',' << complete << '\n' << std::flush;
    }

    std::vector<const Variant*> selected;
    for (const auto& entry : variants) selected.push_back(&entry.second);
    std::sort(selected.begin(), selected.end(), [](const auto* a, const auto* b) { return a->length < b->length; });
    for (int i = 0; i < std::min(12, int(selected.size())); ++i) {
        const auto& seed = *selected[i];
        for (int a = 0; a < n; ++a) for (int b = 0; b < a; ++b) {
            if (conflict(seed.pose[a], seed.pose[b])) throw std::runtime_error("Overlapping survey seed");
        }
        const std::string name = "n" + std::to_string(n) + "_" + std::to_string(i) + ".csv";
        std::ofstream file(output / name);
        file << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
        for (int j = 0; j < n; ++j) {
            const auto& t = seed.pose[j];
            file << n * (n - 1) / 2 + j << ',' << n << ',' << j << ',' << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
        seeds << n << ',' << name << ',' << seed.length << ',' << seed.capacity << ',' << seed.width << ','
              << seed.degrees << ',' << seed.bend << ',' << seed.slope << ',' << seed.offset << '\n';
    }
}

void survey(const std::string& input, const std::filesystem::path& output) {
    std::filesystem::create_directories(output);
    std::ifstream targets(input);
    std::ofstream sweeps(output / "sweeps.csv"), seeds(output / "seeds_index.csv");
    if (!targets || !sweeps || !seeds) throw std::runtime_error("Unable to open survey input or logs");
    sweeps << std::setprecision(14) << "n,test_side,capacity,complete\n";
    seeds << std::setprecision(14) << "n,file,side,capacity,width,angle_degrees,bend,slope,offset\n";
    int n = 0;
    double old = 0, record = 0, hint = 0;
    while (targets >> n >> old >> record >> hint) survey_variants(n, old, hint, output, sweeps, seeds);
}

void write_layouts(const std::string& filename, const std::array<Layout, max_n + 1>& layouts) {
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Unable to write layouts");
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    for (int n = 1; n <= max_n; ++n) {
        for (int j = 0; j < int(layouts[n].size()); ++j) {
            const auto& t = layouts[n][j];
            out << n * (n - 1) / 2 + j << ',' << n << ',' << j << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}

void regions(const std::string& input, const std::string& output, const std::string& near_file,
             const std::string& baseline_file, bool anchored, double margin = 0) {
    std::ifstream targets(input);
    if (!targets) throw std::runtime_error("Unable to read targets");
    const auto near = read_layouts(near_file);
    const auto baseline = read_layouts(baseline_file);
    std::array<Layout, max_n + 1> winners;
    std::cout << std::setprecision(14) << "n,source,old_side,test_side,capacity,regions,angle_degrees,candidate_side\n";
    int n = 0;
    double old = 0, record = 0, hint = 0;
    while (targets >> n >> old >> record >> hint) {
        const double length = margin > 0 ? old + margin : old - std::max(2e-6, 0.02 * (old - record));
        for (const bool from_near : {true, false}) {
            if (margin > 0 && !from_near) continue;
            const auto& seed = from_near ? near.at(n - 1) : baseline.at(n);
            if (seed.empty()) continue;
            auto result = search_regions(seed, length, n, hint, anchored ? 120 : 84,
                                         from_near ? 748811u : 917333u, anchored);
            double after = old;
            if (result.count >= n) {
                result.pose.resize(n);
                for (auto& t : result.pose) {
                    t.x *= region_padding;
                    t.y *= region_padding;
                }
                after = side(result.pose);
                for (int a = 0; a < n; ++a) for (int b = 0; b < a; ++b) {
                    if (conflict(result.pose[a], result.pose[b])) throw std::runtime_error("Overlapping region result");
                }
                if (after <= length + 2e-7 && (winners[n].empty() || after < side(winners[n]))) {
                    winners[n] = std::move(result.pose);
                }
            }
            std::cout << n << ',' << (from_near ? "near" : "baseline") << ',' << old << ',' << length << ','
                      << result.count << ',' << result.width << ',' << result.degrees << ',' << after << '\n' << std::flush;
        }
    }
    write_layouts(output, winners);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 7 && std::string(argv[3]) == "--region-seeds") {
        const double margin = std::stod(argv[6]);
        if (!(margin > 0 && margin < 0.2)) throw std::invalid_argument("Warm margin outside (0, 0.2)");
        regions(argv[1], argv[2], argv[4], argv[5], true, margin);
        return 0;
    }
    if (argc == 6 && (std::string(argv[3]) == "--regions" || std::string(argv[3]) == "--anchored-regions")) {
        regions(argv[1], argv[2], argv[4], argv[5], std::string(argv[3]) == "--anchored-regions");
        return 0;
    }
    if (argc == 4 && std::string(argv[3]) == "--survey") {
        survey(argv[1], argv[2]);
        return 0;
    }
    const bool restore = argc == 4 && std::string(argv[3]) == "--restore";
    const bool stacks = argc == 4 && std::string(argv[3]) == "--stacks";
    const bool fine = argc == 4 && std::string(argv[3]) == "--fine";
    const bool sliding = argc == 4 && std::string(argv[3]) == "--slide";
    const bool seeds = argc == 4 && std::string(argv[3]) == "--seed";
    const bool vee = argc == 4 && std::string(argv[3]) == "--vee";
    const bool arms = argc == 4 && std::string(argv[3]) == "--arms";
    const bool warm = argc == 5 && std::string(argv[3]) == "--warm";
    const bool endcaps = argc == 5 && std::string(argv[3]) == "--endcaps";
    if (argc != 3 && !restore && !stacks && !fine && !sliding && !seeds && !vee && !arms && !warm && !endcaps) {
        std::cerr << "Usage: diagonal_columns targets.tsv candidate.csv [--restore|--stacks|--fine|--slide|--seed|--vee|--arms|--warm margin|--endcaps seeds.csv]\n";
        std::cerr << "       diagonal_columns targets.tsv candidate.csv --regions seeds.csv baseline.csv\n";
        return 2;
    }
    const double warm_margin = warm ? std::stod(argv[4]) : 0;
    if (warm && !(warm_margin > 0 && warm_margin < 0.5)) {
        throw std::invalid_argument("Warm margin must be between zero and half a side unit");
    }
    std::ifstream targets(argv[1]);
    if (!targets) {
        throw std::runtime_error("Unable to read targets");
    }
    const auto near_misses = endcaps ? read_layouts(argv[4]) : std::array<Layout, max_n + 1>{};
    std::array<Layout, max_n + 1> winners;
    std::cout << "n,old_side,target_side,capacity,band_width,angle_degrees,candidate_side\n";
    int n = 0;
    double old = 0, record = 0;
    while (targets >> n >> old >> record) {
        double hint = 0;
        if ((stacks || fine || sliding || seeds || vee || warm || endcaps) && !(targets >> hint)) {
            throw std::runtime_error("This search requires an angle hint");
        }
        const double side_limit = warm ? std::min(old + warm_margin, std::floor(old) + 1 - 4e-7)
                                       : old - std::max(4e-7, 0.02 * (old - record));
        if (endcaps && int(near_misses.at(n - 1).size()) != n - 1) {
            throw std::runtime_error("End cap search requires an n-1 seed for each target");
        }
        auto best = endcaps ? search_endcaps(near_misses[n - 1], side_limit, n, hint)
                           : arms ? search_arms(side_limit, n) : vee ? search_v(side_limit, n, hint)
                           : (sliding || warm) ? search_sliding(side_limit, n, hint, warm)
                           : stacks ? search_stacks(side_limit, hint)
                           : (fine || seeds) ? search_fine(side_limit, n, hint) : search(side_limit, n, restore);
        if (best.count >= n) {
            best.pose.resize(n);
            winners[n] = std::move(best.pose);
        } else if (seeds && best.count == n - 1) {
            winners[n - 1] = std::move(best.pose);
        }
        std::cout << std::setprecision(14) << n << ',' << old << ',' << side_limit << ',' << best.count << ','
                  << best.width << ',' << best.degrees << ',' << (winners[n].empty() ? old : side(winners[n]))
                  << '\n' << std::flush;
    }
    write_layouts(argv[2], winners);
    return 0;
}
