// Keep the tilted band fixed while exchanging compatible sets of upright squares.
#include <iomanip>
#include <iostream>
#include <filesystem>
#include <map>
#include <string_view>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double pitch = 1.0 + 5e-9;
constexpr double wall_gap = 2e-9;
constexpr int cell_width = 34;

struct TileIndex {
    const Layout& tiles;
    std::array<std::vector<int>, cell_width * cell_width> cells;

    explicit TileIndex(const Layout& pose) : tiles(pose) {
        for (int i = 0; i < int(tiles.size()); ++i) {
            const auto& t = tiles[i];
            cells[int(t.y) * cell_width + int(t.x)].push_back(i);
        }
    }

    template <typename Visit>
    bool conflicts(const Tile& t, Visit visit) const {
        const int right = std::min(cell_width - 1, int(t.x + distance_limit));
        const int top = std::min(cell_width - 1, int(t.y + distance_limit));
        for (int y = std::max(0, int(t.y - distance_limit)); y <= top; ++y) {
            for (int x = std::max(0, int(t.x - distance_limit)); x <= right; ++x) {
                for (int i : cells[y * cell_width + x]) {
                    if (conflict(t, tiles[i]) && visit(i)) return true;
                }
            }
        }
        return false;
    }

    bool overlaps(const Tile& t) const { return conflicts(t, [](int) { return true; }); }
};

bool inside(const Tile& t, double length) {
    return std::min(t.x, t.y) >= t.half + wall_gap && std::max(t.x, t.y) + t.half <= length - wall_gap;
}

bool feasible(const Layout& pose) {
    for (int i = 0; i < int(pose.size()); ++i) {
        for (int j = 0; j < i; ++j) {
            if (conflict(pose[i], pose[j])) return false;
        }
    }
    return true;
}

Layout transpose(Layout pose) {
    for (auto& t : pose) t = tile(t.y, t.x, -t.angle);
    return pose;
}

struct CachedRow {
    Layout poses;
    std::vector<std::pair<int, int>> conflicts;
};

struct Exchange {
    const Layout& tilted;
    TileIndex old_index;
    std::vector<Edges> graph;
    Matching matching;
    Layout best;
    double best_side;
    int trials = 0;

    Exchange(const Layout& fixed, const Layout& original)
        : tilted(fixed), old_index(original), graph(original.size()), matching(graph, 0), best(fixed), best_side(0) {
        best.insert(best.end(), original.begin(), original.end());
        if (!best.empty()) best_side = side(best);
    }

    void cache(CachedRow& row, const Tile& pose) const {
        const int j = int(row.poses.size());
        row.poses.push_back(pose);
        old_index.conflicts(pose, [&](int i) {
            row.conflicts.emplace_back(i, j);
            return false;
        });
    }

    void offer(const std::vector<const CachedRow*>& rows) {
        ++trials;
        int proposed_count = 0;
        for (const auto* row : rows) proposed_count += int(row->poses.size());
        if (proposed_count == 0) return;
        // Put the new layer on the right so matching can retain it on ties.
        const auto& old = old_index.tiles;
        const int combined = int(tilted.size() + old.size()) + proposed_count;
        const int stop = combined - int(best.size()) + 1;
        if (stop <= 0) return;
        for (auto& edges : graph) edges.count = 0;
        int offset = 0;
        for (const auto* row : rows) {
            for (const auto& [i, j] : row->conflicts) {
                auto& edges = graph[i];
                if (edges.count == int(edges.indexes.size())) throw std::logic_error("Too many row conflicts");
                edges.indexes[edges.count++] = offset + j;
            }
            offset += int(row->poses.size());
        }
        matching.reset(proposed_count);
        const int total = combined - matching.solve(stop);
        if (total < int(best.size())) return;
        Layout proposed;
        proposed.reserve(proposed_count);
        for (const auto* row : rows) {
            proposed.insert(proposed.end(), row->poses.begin(), row->poses.end());
        }
        auto candidate = matching.independent_set(old, proposed);
        candidate.insert(candidate.end(), tilted.begin(), tilted.end());
        if (int(candidate.size()) != total) throw std::logic_error("Unexpected matching capacity");
        const double length = side(candidate);
        if (candidate.size() > best.size() || length < best_side - 1e-9) {
            best_side = length;
            best = std::move(candidate);
        }
    }
};

double phase(double value) {
    double result = std::fmod(value, pitch);
    if (result < 0) result += pitch;
    return result < pitch - 1e-10 ? result : 0;
}

std::vector<double> phases(const Layout& original, double length, bool vertical) {
    const double slack = phase(length - 1 - 2 * wall_gap);
    std::vector<double> samples;
    for (int i = 0; i <= 8; ++i) samples.push_back(slack * i / 8);
    for (double offset : {0.25, 0.5, 0.75}) samples.push_back(offset * pitch);
    std::map<int, std::pair<int, double>> hits;
    for (const auto& t : original) {
        const double p = phase((vertical ? t.y : t.x) - 0.5 - wall_gap);
        auto& [count, sum] = hits[int(std::round(p / 0.001))];
        ++count;
        sum += p;
    }
    std::vector<std::pair<int, double>> ranked;
    for (const auto& [_, hit] : hits) ranked.emplace_back(hit.first, hit.second / hit.first);
    std::sort(ranked.rbegin(), ranked.rend());
    for (int i = 0; i < std::min(5, int(ranked.size())); ++i) samples.push_back(ranked[i].second);
    std::sort(samples.begin(), samples.end());
    samples.erase(std::unique(samples.begin(), samples.end(), [](double a, double b) {
        return b - a < 1e-7;
    }), samples.end());
    return samples;
}

struct Interval { double lo, hi; };

bool clip(Interval& interval, double multiplier, double offset, double radius) {
    if (std::abs(multiplier) < 1e-14) return std::abs(offset) <= radius;
    const double x = (-radius - offset) / multiplier, y = (radius - offset) / multiplier;
    interval.lo = std::max(interval.lo, std::min(x, y));
    interval.hi = std::min(interval.hi, std::max(x, y));
    return interval.lo <= interval.hi;
}

std::array<Layout, 2> greedy_row(const Layout& fixed, double y, double length) {
    const double first = 0.5 + wall_gap, last = length - first;
    std::vector<Interval> forbidden;
    for (const auto& t : fixed) {
        const double limit = 0.5 + t.half + 4e-9, dy = y - t.y;
        if (std::abs(dy) >= limit) continue;
        Interval block{-limit, limit};
        if (clip(block, t.c, t.s * dy, limit) && clip(block, -t.s, t.c * dy, limit)) {
            forbidden.push_back({t.x + block.lo, t.x + block.hi});
        }
    }
    std::array<Layout, 2> choices;
    for (int reverse = 0; reverse < 2; ++reverse) {
        std::sort(forbidden.begin(), forbidden.end(), [](auto a, auto b) { return a.lo < b.lo; });
        double x = first;
        const auto add_until = [&](double stop) {
            while (x <= last && x < stop) {
                choices[reverse].push_back(tile(reverse ? length - x : x, y, 0));
                x += pitch;
            }
        };
        for (const auto [lo, hi] : forbidden) {
            add_until(lo - wall_gap);
            x = std::max(x, hi + wall_gap);
        }
        add_until(last + wall_gap);
        for (auto& block : forbidden) block = {length - block.hi, length - block.lo};
    }
    return choices;
}

void search_rows(Exchange& exchange, double length, bool vertical, bool staggered) {
    const auto fixed = vertical ? transpose(exchange.tilted) : exchange.tilted;
    const auto old = vertical ? transpose(exchange.old_index.tiles) : exchange.old_index.tiles;
    const TileIndex index(fixed);
    const auto between = phases(old, length, true), along = phases(old, length, false);
    const double start = 0.5 + wall_gap, finish = length - start;
    for (double across : between) {
        std::vector<double> row_y;
        for (double y = start + across; y <= finish; y += pitch) row_y.push_back(y);
        const auto cache = [&](CachedRow& row, const Tile& t) {
            if (!index.overlaps(t)) exchange.cache(row, vertical ? tile(t.y, t.x, -t.angle) : t);
        };
        std::vector<std::map<double, CachedRow>> phased(row_y.size());
        std::vector<const CachedRow*> proposed(row_y.size());
        const double slack = phase(length - 1 - 2 * wall_gap);
        const std::vector<double> shifts = staggered ? std::vector<double>{slack, -slack, 0.5, 0.5 * slack} :
                                                      std::vector<double>{0};
        for (double base : along) {
            for (double shift : shifts) {
                for (size_t row = 0; row < row_y.size(); ++row) {
                    const double offset = phase(base + (row % 2) * shift);
                    auto [it, fresh] = phased[row].try_emplace(offset);
                    if (fresh) {
                        it->second.poses.reserve(size_t(length));
                        it->second.conflicts.reserve(4 * size_t(length));
                        for (double x = start + offset; x <= finish; x += pitch) {
                            cache(it->second, tile(x, row_y[row], 0));
                        }
                    }
                    proposed[row] = &it->second;
                }
                exchange.offer(proposed);
            }
        }
        if (!staggered) continue;
        std::vector<std::array<CachedRow, 2>> greedy(row_y.size());
        for (size_t row = 0; row < row_y.size(); ++row) {
            const auto choices = greedy_row(fixed, row_y[row], length);
            for (size_t side = 0; side < choices.size(); ++side) {
                for (const auto& t : choices[side]) cache(greedy[row][side], t);
            }
        }
        for (int pattern = 0; pattern < 4; ++pattern) {
            for (size_t row = 0; row < row_y.size(); ++row) {
                proposed[row] = &greedy[row][(pattern % 2) ^ (pattern >= 2 && row % 2)];
            }
            exchange.offer(proposed);
        }
    }
}

std::pair<Layout, Layout> split(const Layout& seed, double length, double x_bias, double y_bias,
                                double dx, double dy, double upright) {
    const auto box = bounds(seed);
    const double width = (box[2] - box[0] - 1) * pitch + 1;
    const double height = (box[3] - box[1] - 1) * pitch + 1;
    const double origin_x = wall_gap * 2 + x_bias * (length - 4 * wall_gap - width);
    const double origin_y = wall_gap * 2 + y_bias * (length - 4 * wall_gap - height);
    Layout fixed, old;
    for (auto t : seed) {
        t.x = (t.x - box[0]) * pitch + origin_x;
        t.y = (t.y - box[1]) * pitch + origin_y;
        if (std::abs(std::remainder(t.angle, pi / 2)) <= upright) {
            if (inside(t, length)) old.push_back(t);
        } else {
            t.x += dx;
            t.y += dy;
            if (inside(t, length)) fixed.push_back(t);
        }
    }
    const TileIndex index(fixed);
    std::erase_if(old, [&](const Tile& t) { return index.overlaps(t); });
    return {fixed, old};
}

void control() {
    const Layout fixed;
    Layout original;
    for (int x = 0; x < 3; ++x) for (int y = 0; y < 3; ++y) {
        if (x != 1 || y != 1) original.push_back(tile(0.5 + 2e-9 + pitch * x, 0.5 + 2e-9 + pitch * y, 0));
    }
    Exchange fill(fixed, original);
    search_rows(fill, 3.01, false, false);
    search_rows(fill, 3.01, true, true);
    if (fill.best.size() != 9 || !feasible(fill.best)) throw std::logic_error("Grid control failed");
    const Layout diamond{tile(2, 2, pi / 4)};
    const Layout empty;
    Exchange tilted(diamond, empty);
    search_rows(tilted, 4, false, true);
    if (tilted.best.size() <= 1 || !feasible(tilted.best)) throw std::logic_error("Tilted control failed");
    std::cout << "Grid and tilted-band controls passed\n";
}

using Winners = std::map<int, Layout>;

void write_layouts(std::ostream& out, const Winners& layouts) {
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(16);
    for (const auto& [n, pose] : layouts) for (int i = 0; i < n; ++i) {
        const auto& t = pose[i];
        out << n * (n - 1) / 2 + i << ',' << n << ',' << i << ',' << t.x << ',' << t.y << ',' << t.angle << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--check") {
        control();
        return 0;
    }
    if (argc < 4 || argc > 6 || (argc == 6 && std::string_view(argv[5]) != "quick")) {
        std::cerr << "Usage: row_exchange seeds.txt trials.csv full_count.csv [families_dir [quick]]\n";
        return 2;
    }
    std::ifstream input(argv[1]);
    std::ofstream trials(argv[2]), offers(argv[3]);
    if (!input || !trials || !offers) throw std::runtime_error("Unable to open inputs or outputs");
    trials << "n,seed,seed_count,reference,test_side,retained,plain_count,staggered_count,plans,best_full_side\n"
           << std::setprecision(16);
    Winners best;
    std::map<std::string, Winners> by_seed;
    const bool quick = argc == 6;
    int n, count;
    double reference;
    std::string source;
    const std::vector<std::pair<double, double>> offsets{{0, 0}, {-0.003, 0}, {0.003, 0},
        {0, -0.003}, {0, 0.003}, {-0.01, 0}, {0.01, 0}, {0, -0.01}, {0, 0.01}};
    const std::vector<std::pair<double, double>> anchors = quick ?
        std::vector<std::pair<double, double>>{{0.5, 0.5}} :
        std::vector<std::pair<double, double>>{{0.5, 0.5}, {0, 0}, {1, 1}};
    while (input >> n >> reference >> source >> count) {
        if (n < 1 || n > max_n || count < 1 || count > max_n || !std::isfinite(reference) || reference <= 1 || reference > 32) {
            throw std::runtime_error("Invalid seed header");
        }
        if (source.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos) {
            throw std::runtime_error("Invalid seed label");
        }
        Layout seed;
        for (int i = 0; i < count; ++i) {
            double x, y, angle;
            if (!(input >> x >> y >> angle) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(angle)) {
                throw std::runtime_error("Invalid seed coordinates");
            }
            seed.push_back(tile(x, y, angle));
        }
        const bool different_upright_sets = std::any_of(seed.begin(), seed.end(), [](const Tile& t) {
            const double angle = std::abs(std::remainder(t.angle, pi / 2));
            return angle > 0.002 && angle <= 0.018;
        });
        for (double margin : {-1e-6, 0.004, 0.015}) {
            const double length = reference + margin;
            int retained = 0, plain = 0, staggered = 0, plans = 0;
            double full_side = 0;
            for (double upright : {0.002, 0.018}) {
                if (upright == 0.018 && !different_upright_sets) continue;
                for (const auto& [dx, dy] : offsets) {
                    for (const auto& [x_bias, y_bias] : anchors) {
                        const auto [fixed, original] = split(seed, length, x_bias, y_bias, dx, dy, upright);
                        retained = std::max(retained, int(fixed.size() + original.size()));
                        Exchange exchange(fixed, original);
                        search_rows(exchange, length, false, false);
                        search_rows(exchange, length, true, false);
                        plain = std::max(plain, int(exchange.best.size()));
                        search_rows(exchange, length, false, true);
                        search_rows(exchange, length, true, true);
                        staggered = std::max(staggered, int(exchange.best.size()));
                        plans += exchange.trials;
                        if (int(exchange.best.size()) < n) continue;
                        exchange.best.resize(n);
                        const double candidate = side(exchange.best);
                        if ((full_side == 0 || candidate < full_side) && feasible(exchange.best)) {
                            full_side = candidate;
                            auto& leader = best[n];
                            if (leader.empty() || candidate < side(leader)) leader = exchange.best;
                            if (argc >= 5) {
                                auto& family = by_seed[source][n];
                                if (family.empty() || candidate < side(family)) family = std::move(exchange.best);
                            }
                        }
                    }
                }
            }
            trials << n << ',' << source << ',' << count << ',' << reference << ',' << length << ',' << retained
                   << ',' << plain << ',' << staggered << ',' << plans << ',' << full_side << '\n' << std::flush;
            std::cout << n << ' ' << source << " test " << std::setprecision(10) << length << ", count "
                      << retained << " -> " << plain << " -> " << staggered << '\n' << std::flush;
        }
    }
    write_layouts(offers, best);
    if (argc >= 5) {
        const std::filesystem::path directory(argv[4]);
        std::filesystem::create_directories(directory);
        for (const auto& [label, layouts] : by_seed) {
            std::ofstream output(directory / (label + ".csv"));
            if (!output) throw std::runtime_error("Unable to write the family results");
            write_layouts(output, layouts);
        }
    }
    std::cout << "Wrote " << best.size() << " full-count geometries\n";
}
