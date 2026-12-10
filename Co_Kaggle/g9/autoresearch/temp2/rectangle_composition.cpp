// Catalogue corner crops, then compose them using straight cuts or five regions.
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>

#include "crop_windows.hpp"

namespace {
using namespace packing;
constexpr double dilation = 1.0 + 5e-9;

struct Trim {
    int donor = 0;
    int symmetry = 0;
};

Tile transform(const Tile& t, const Borders& box, int symmetry) {
    const bool reflect_x = symmetry & 1;
    const bool reflect_y = symmetry & 2;
    const bool swap = symmetry & 4;
    const double x = reflect_x ? box[2] - t.x : t.x - box[0];
    const double y = reflect_y ? box[3] - t.y : t.y - box[1];
    const double angle = ((reflect_x != reflect_y) != swap) ? -t.angle : t.angle;
    return swap ? tile(y, x, angle) : tile(x, y, angle);
}

struct Region {
    int x, y, width, height;
};

struct FiveRegions {
    int count;
    std::array<Region, 5> pieces;
};

struct Table {
    const int unit, stride;
    const std::vector<Layout>& layouts;
    std::vector<Borders> boxes;
    std::vector<std::uint16_t> capacities;
    std::vector<Trim> crops;
    std::vector<int> cuts;
    int crop_cells = 0;

    Table(int resolution, int max_side, const std::vector<Layout>& donors)
        : unit(resolution), stride(max_side + 1), layouts(donors),
          boxes(layouts.size()), capacities(stride * stride), crops(stride * stride), cuts(stride * stride) {}

    int index(int w, int h) const { return w * stride + h; }
    int grid(int w, int h) const { return (w / unit) * (h / unit); }
    int size(double span) const { return int(std::ceil(span * unit - 1e-8)); }
    int count(int w, int h) const { return capacities[index(w, h)]; }

    void record(int w, int h, int count, Trim trim) {
        const int i = index(w, h);
        if (count <= grid(w, h) || count <= capacities[i]) return;
        if (!crops[i].donor) ++crop_cells;
        capacities[i] = count;
        crops[i] = trim;
    }

    void catalogue() {
        for (int donor = 1; donor < int(layouts.size()); ++donor) {
            const auto& pose = layouts[donor];
            if (pose.empty()) continue;
            boxes[donor] = bounds(pose);
            const auto& box = boxes[donor];
            const int w = std::min(stride - 1, size(box[2] - box[0]));
            const int h = std::min(stride - 1, size(box[3] - box[1]));
            const int pitch = h + 1;
            std::vector<std::uint16_t> histogram((w + 1) * pitch);
            for (int symmetry = 0; symmetry < 4; ++symmetry) {
                std::fill(histogram.begin(), histogram.end(), 0);
                for (const auto& t : pose) {
                    const auto p = transform(t, box, symmetry);
                    const int x = size(p.x + p.half), y = size(p.y + p.half);
                    if (x <= w && y <= h) ++histogram[x * pitch + y];
                }
                for (int x = unit; x <= w; ++x) {
                    int sum = 0;
                    for (int y = unit; y <= h; ++y) {
                        const int cell = x * pitch + y;
                        sum += histogram[cell];
                        const int total = sum + histogram[cell - pitch];
                        histogram[cell] = total;
                        record(x, y, total, {donor, symmetry});
                        record(y, x, total, {donor, symmetry | 4});
                    }
                }
            }
        }
    }

    void optimize() {
        for (int w = unit; w < stride; ++w) {
            for (int h = unit; h < stride; ++h) {
                const int cell = index(w, h);
                int best = capacities[cell], choice = 0;
                const auto offer = [&](int candidate, int option) {
                    if (candidate > best) {
                        best = candidate;
                        choice = option;
                    }
                };
                if (grid(w, h) >= best) {
                    best = grid(w, h);
                    crops[cell] = {};
                }
                offer(count(w - 1, h), 1);
                offer(count(w, h - 1), -1);
                for (int x = unit; 2 * x <= w; ++x) {
                    offer(count(x, h) + count(w - x, h), x);
                }
                for (int y = unit; 2 * y <= h; ++y) {
                    offer(count(w, y) + count(w, h - y), -y);
                }
                capacities[cell] = best;
                cuts[cell] = choice;
            }
        }
    }

    void place(Layout& result, Region region) const {
        const auto [x, y, w, h] = region;
        if (!count(w, h)) return;
        const int cell = index(w, h), cut = cuts[cell];
        if (cut == 1) {
            place(result, {x, y, w - 1, h});
        } else if (cut == -1) {
            place(result, {x, y, w, h - 1});
        } else if (cut > 1) {
            place(result, {x, y, cut, h});
            place(result, {x + cut, y, w - cut, h});
        } else if (cut < -1) {
            place(result, {x, y, w, -cut});
            place(result, {x, y - cut, w, h + cut});
        } else if (const auto [donor, symmetry] = crops[cell]; donor) {
            for (const auto& t : layouts[donor]) {
                const auto p = transform(t, boxes[donor], symmetry);
                if (size(p.x + p.half) <= w && size(p.y + p.half) <= h) {
                    result.push_back(tile(p.x + double(x) / unit, p.y + double(y) / unit, p.angle));
                }
            }
        } else {
            for (int i = 0; i < w / unit; ++i) {
                for (int j = 0; j < h / unit; ++j) {
                    result.push_back(tile(double(x) / unit + i + 0.5, double(y) / unit + j + 0.5, 0));
                }
            }
        }
    }

    FiveRegions partition(int s, int a, int b, int c, int d) const {
        const int count = this->count(a, d) + this->count(b, s - d) + this->count(s - b, s - c)
                        + this->count(s - a, c) + this->count(b - a, d - c);
        return {count, {{{0, 0, a, d}, {0, d, b, s - d}, {b, c, s - b, s - c},
                         {a, 0, s - a, c}, {a, c, b - a, d - c}}}};
    }

    FiveRegions compose(int s) const {
        FiveRegions best{count(s, s), {{{0, 0, s, s}, {}, {}, {}, {}}}};
        for (int a = unit; a * 2 <= s; ++a) {
            for (int c = unit; c * 2 <= s; ++c) {
                const auto candidate = partition(s, a, s - a, c, s - c);
                if (candidate.count > best.count) best = candidate;
            }
        }
        if (s < 2 * unit) return best;
        std::mt19937 rng(1735 + s);
        std::uniform_int_distribution<int> cut(unit, s - unit);
        for (int i = 0; i < 25000; ++i) {
            int a = cut(rng), b = cut(rng), c = cut(rng), d = cut(rng);
            if (a > b) std::swap(a, b);
            if (c > d) std::swap(c, d);
            const auto candidate = partition(s, a, b, c, d);
            if (candidate.count > best.count) best = candidate;
        }
        return best;
    }

    FiveRegions phased_partitions(int s, FiveRegions best) const {
        // Keep cuts aligned with both opposite walls' grids, including asymmetric splits.
        std::vector<int> positions;
        const int slack = s % unit;
        for (int i = unit; i <= s - unit; i += unit) {
            positions.push_back(i);
            if (slack && i + slack <= s - unit) positions.push_back(i + slack);
        }
        for (int a : positions) for (int b : positions) {
            if (b < a) continue;
            for (int c : positions) for (int d : positions) {
                if (d < c) continue;
                const auto candidate = partition(s, a, b, c, d);
                if (candidate.count > best.count) best = candidate;
            }
        }
        return best;
    }

    Layout reconstruct(const FiveRegions& plan) const {
        Layout result;
        result.reserve(plan.count);
        for (const auto& region : plan.pieces) place(result, region);
        if (int(result.size()) != plan.count) throw std::logic_error("Composition count mismatch");
        for (auto& t : result) {
            t.x *= dilation;
            t.y *= dilation;
        }
        return result;
    }
};

bool feasible(const Layout& pose) {
    for (int i = 0; i < int(pose.size()); ++i) {
        for (int j = 0; j < i; ++j) {
            if (conflict(pose[i], pose[j])) return false;
        }
    }
    return true;
}

void check() {
    const double middle = 1 + std::sqrt(2.0) / 4;
    const double far = 2 * middle - 0.5;
    std::vector<Layout> bank(6);
    bank[5] = {tile(0.5, 0.5, 0), tile(far, 0.5, 0), tile(0.5, far, 0),
               tile(far, far, 0), tile(middle, middle, pi / 4)};
    Table table(24, 24 * 8, bank);
    table.catalogue();
    table.optimize();
    const int width = table.size(side(bank[5]));
    const auto crop = table.reconstruct({5, {{{0, 0, width, width}, {}, {}, {}, {}}}});
    if (!feasible(crop)) throw std::logic_error("Crop control failed the overlap check");
    const auto four = table.reconstruct(table.partition(2 * width, width, width, width, width));
    if (four.size() != 20 || !feasible(four)) throw std::logic_error("Region join control failed");
    const auto plan = table.compose(2 * width);
    if (plan.count < 25 || !feasible(table.reconstruct(plan))) {
        throw std::logic_error("Composition control failed to recover the grid");
    }
    std::cout << "Controls passed for a five-square crop, four joined crops and the grid fallback\n";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--check") {
        check();
        return 0;
    }
    if (argc < 6 || argc > 8) {
        std::cerr << "Usage: rectangle_composition donors.csv sides.tsv trials.csv offers.csv resolution "
                     "[warm_margin [extra_donors.txt]]\n";
        return 2;
    }
    const int unit = std::stoi(argv[5]);
    if (unit < 2 || unit > 64) throw std::invalid_argument("Resolution must be between 2 and 64");
    const double warm_margin = argc >= 7 ? std::stod(argv[6]) : 0;
    if (!std::isfinite(warm_margin) || warm_margin < 0 || warm_margin > 1) {
        throw std::invalid_argument("Warm margin must be between 0 and 1");
    }
    auto starting = read_layouts(argv[1]);
    std::vector<Layout> layouts;
    layouts.reserve(starting.size());
    for (auto& pose : starting) layouts.push_back(std::move(pose));
    if (argc == 8) {
        std::ifstream extra(argv[7]);
        if (!extra) throw std::runtime_error("Unable to open the extra donors");
        Layout pose;
        while (read_crop_donor(extra, pose)) layouts.push_back(std::move(pose));
    }
    std::ifstream sides(argv[2]);
    std::ofstream trials(argv[3]), offers(argv[4]);
    if (!sides || !trials || !offers) throw std::runtime_error("Unable to open side table or output");
    trials << "n,old_side,test_side,guillotine_count,composed_count,deficit,valid,offered_side,phase_scan\n";
    offers << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(16);
    trials << std::setprecision(15);
    int n = 0;
    double previous = 0;
    std::vector<std::pair<int, double>> targets;
    while (sides >> n >> previous) {
        if (n < 1 || n > max_n || previous < 1 || previous > 32 || !std::isfinite(previous)) {
            throw std::invalid_argument("Invalid target count or side");
        }
        targets.emplace_back(n, previous);
        if (warm_margin > 0) layouts[n].clear();
    }
    std::sort(targets.begin(), targets.end());

    Table table(unit, 32 * unit, layouts);
    table.catalogue();
    std::cout << "Populated " << table.crop_cells << " rectangle sizes above grid capacity\n" << std::flush;
    table.optimize();
    std::cout << "Finished the straight-cut table\n" << std::flush;
    std::vector<FiveRegions> plans(table.stride);
    std::vector<bool> phased(table.stride);

    int saved = 0;
    for (const auto& [n, previous] : targets) {
        int limit = int(std::floor((previous - 1e-8) * unit));
        if (limit < unit) continue;
        const int ceiling = std::min(table.stride - 1, int(std::floor((previous + warm_margin - 1e-8) * unit)));
        for (; limit <= ceiling; ++limit) {
            auto& plan = plans.at(limit);
            if (plan.count == 0) plan = table.compose(limit);
            if (warm_margin == 0 && plan.count == n - 1 && !phased[limit]) {
                plan = table.phased_partitions(limit, plan);
                phased[limit] = true;
            }
            if (plan.count >= n || limit == ceiling) break;
        }
        const auto& plan = plans.at(limit);
        bool valid = false;
        double offered = 0;
        if (plan.count >= n) {
            auto pose = table.reconstruct(plan);
            pose.resize(n);
            offered = side(pose);
            valid = feasible(pose);
            if (valid && offered < previous + warm_margin - 1e-8) {
                ++saved;
                for (int i = 0; i < n; ++i) {
                    const auto& t = pose[i];
                    offers << n * (n - 1) / 2 + i << ',' << n << ',' << i << ','
                           << t.x << ',' << t.y << ',' << t.angle << '\n';
                }
            }
        }
        trials << n << ',' << previous << ',' << double(limit) / unit << ',' << table.count(limit, limit)
               << ',' << plan.count << ',' << n - plan.count << ',' << valid << ',' << offered << ',' << phased[limit] << '\n';
    }
    std::cout << "Saved " << saved << " full layouts under the side allowance\n";
}
