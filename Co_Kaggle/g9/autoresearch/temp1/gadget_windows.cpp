// Find dense rectangular subpackings by sweeping the admissible window origins.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <tuple>
#include <vector>

#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double padding = 6e-8;
constexpr double step = 1.0 + padding;

struct Bounds {
    double left, right, bottom, top;
};

struct SweepInput {
    std::vector<Bounds> tiles;
    std::vector<int> by_left;
    std::vector<int> by_right;
    std::vector<int> by_top;

    explicit SweepInput(const Layout& pose) {
        for (const auto& t : pose) {
            tiles.push_back({t.x - t.half, t.x + t.half, t.y - t.half, t.y + t.half});
            by_left.push_back(int(by_left.size()));
            by_right.push_back(int(by_right.size()));
            by_top.push_back(int(by_top.size()));
        }
        std::sort(by_left.begin(), by_left.end(), [&](int a, int b) { return tiles[a].left < tiles[b].left; });
        std::sort(by_right.begin(), by_right.end(), [&](int a, int b) { return tiles[a].right < tiles[b].right; });
        std::sort(by_top.begin(), by_top.end(), [&](int a, int b) { return tiles[a].top < tiles[b].top; });
    }
};

struct Tree {
    std::array<int, max_n * 4> count{};
    std::array<int, max_n * 4> carry{};
    int size;

    explicit Tree(int size_) : size(size_) {}

    void add(int from, int to, int inc, int node, int left, int right) {
        if (from <= left && right <= to) {
            carry[node] += inc;
            count[node] += inc;
            return;
        }
        const int half = (left + right) / 2;
        if (from <= half) {
            add(from, to, inc, node * 2, left, half);
        }
        if (to > half) {
            add(from, to, inc, node * 2 + 1, half + 1, right);
        }
        count[node] = carry[node] + std::max(count[2*node], count[2*node+1]);
    }

    void add(int from, int to, int inc) {
        if (from <= to) {
            add(from, to, inc, 1, 0, size - 1);
        }
    }

    int best() const {
        int node = 1, left = 0, right = size - 1;
        while (left < right) {
            const int half = (left + right) / 2;
            if (count[2*node] >= count[2*node+1]) {
                node *= 2;
                right = half;
            } else {
                node = 2*node + 1;
                left = half + 1;
            }
        }
        return left;
    }
};

struct Window {
    int count = 0;
    double x = 0, y = 0;
};

Window window(const SweepInput& input, double width, double height, int desired) {
    const auto& bounds = input.tiles;
    const int n = int(bounds.size());
    std::array<double, max_n> starts{};
    std::array<int, max_n> low{}, high{};
    for (int j = 0; j < n; ++j) {
        const int i = input.by_top[j];
        starts[j] = bounds[i].top - height;
        low[i] = j;
    }
    for (int i = 0; i < n; ++i) {
        high[i] = int(std::upper_bound(starts.begin(), starts.begin() + n, bounds[i].bottom)
                     - starts.begin()) - 1;
    }
    Tree tree(n);
    int remove = 0;
    Window best;
    for (int i : input.by_right) {
        const double x = bounds[i].right - width;
        while (remove < n && bounds[input.by_left[remove]].left < x) {
            const int j = input.by_left[remove++];
            tree.add(low[j], high[j], -1);
        }
        tree.add(low[i], high[i], 1);
        if (tree.count[1] > best.count && tree.count[1] >= desired) {
            best = {tree.count[1], x, starts[tree.best()]};
        }
    }
    return best;
}

Layout extract(const Layout& pose, const SweepInput& input, const Window& w,
               double width, double height) {
    Layout result;
    for (int i = 0; i < int(pose.size()); ++i) {
        const auto& b = input.tiles[i];
        if (b.left + 1e-12 >= w.x && b.bottom + 1e-12 >= w.y &&
            b.right <= w.x + width + 1e-12 && b.top <= w.y + height + 1e-12) {
            result.push_back(pose[i]);
        }
    }
    return result;
}

struct Component {
    int w, h, count, source;
    double offset;
    Layout pose;
};

struct Best {
    double side;
    Layout pose;
};

void construct(const Component& core, std::array<Best, max_n + 1>& best) {
    const int w = core.w, h = core.h, extra = core.count - w*h;
    const auto b = bounds(core.pose);
    for (int k = std::max(w, h); k <= 31; ++k) {
        const double target = k*step + core.offset + padding;
        for (int bonus = 1; bonus <= extra && k*k + bonus <= max_n; ++bonus) {
            const int n = k*k + bonus;
            if (target + 1e-7 >= best[n].side) {
                continue;
            }
            Layout made;
            for (int i = 0; i < w*h + bonus; ++i) {
                auto t = core.pose[i];
                t.x -= b[0];
                t.y -= b[1];
                made.push_back(t);
            }
            for (int x = 0; x < k; ++x) {
                for (int y = 0; y < k; ++y) {
                    if (y >= h) {
                        made.push_back(tile(0.5 + x * step, 0.5 + y * step + core.offset + padding, 0));
                    } else if (x >= w) {
                        made.push_back(tile(0.5 + x * step + core.offset + padding, 0.5 + y * step, 0));
                    }
                }
            }
            if (int(made.size()) != n) {
                throw std::runtime_error("Incorrect gadget capacity");
            }
            const auto length = side(made);
            if (length + 1e-7 < best[n].side) {
                std::cout << n << ',' << core.source << ',' << w << ',' << h << ',' << bonus << ','
                          << std::setprecision(13) << best[n].side << ',' << length << '\n';
                best[n] = {length, std::move(made)};
            }
        }
    }
}

void save(const std::string& path, const std::array<Best, max_n + 1>& best) {
    std::ofstream out(path);
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    for (int n = 1; n <= max_n; ++n) {
        const auto& pose = best[n].pose;
        for (int j = 0; j < int(pose.size()); ++j) {
            const auto& t = pose[j];
            out << n * (n - 1) / 2 + j << ',' << n << ',' << j << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: gadget_windows baseline.csv output.csv donor_low donor_high donor_stride fraction_mode\n";
        return 2;
    }
    const auto base = read_layouts(argv[1]);
    std::array<Best, max_n + 1> best;
    std::array<double, max_n + 1> original{};
    for (int n = 1; n <= max_n; ++n) {
        const auto ceiling = std::ceil(std::sqrt(n));
        original[n] = base[n].empty() ? ceiling : std::min(ceiling, side(base[n]));
        best[n].side = original[n];
    }
    const bool lower = std::stoi(argv[6]) == 0;
    const std::vector<double> fractions = lower
        ? std::vector<double>{0.465, 0.487, 0.501, 0.512, 0.525, 0.5345, 0.551, 0.566}
        : std::vector<double>{0.58, 0.603, 0.635, 0.665, 0.701, 0.735, 0.773, 0.802, 0.841, 0.879, 0.918, 0.956};
    std::size_t done = 0;
    for (int m = std::stoi(argv[3]); m <= std::stoi(argv[4]); m += std::stoi(argv[5])) {
        const auto& donor = base[m];
        if (donor.empty()) {
            continue;
        }
        const auto b = bounds(donor);
        const int max_w = int(std::ceil(b[2] - b[0]));
        const int max_h = int(std::ceil(b[3] - b[1]));
        const auto input = SweepInput(donor);
        for (double frac : fractions) {
            std::array<int, 32> needs{};
            for (int max_extent = 1; max_extent <= 31; ++max_extent) {
                needs[max_extent] = 100;
                for (int k = max_extent; k <= 31; ++k) {
                    for (int bonus = 1; bonus < needs[max_extent] && k*k + bonus <= max_n; ++bonus) {
                        if (best[k*k+bonus].side > k + frac + 3e-6) {
                            needs[max_extent] = bonus;
                            break;
                        }
                    }
                }
            }
            for (int w = 2; w <= std::min(max_w, 31); ++w) {
                for (int h = 2; h <= std::min(max_h, 31); ++h) {
                    const int needed = w*h + needs[std::max(w, h)];
                    if (needed > m || needed < 6 || (w + frac)*(h + frac) < needed) {
                        continue;
                    }
                    const double width = w + frac, height = h + frac;
                    const auto found = window(input, width, height, needed);
                    ++done;
                    if (found.count < needed) {
                        continue;
                    }
                    auto extracted = extract(donor, input, found, width, height);
                    if (int(extracted.size()) < needed) {
                        continue;
                    }
                    const auto ext = bounds(extracted);
                    const double offset = std::max(ext[2] - ext[0] - w, ext[3] - ext[1] - h);
                    const int count = int(extracted.size());
                    construct({w, h, count, m, offset, std::move(extracted)}, best);
                }
            }
        }
        if (m % 50 < std::stoi(argv[5])) {
            std::cout << "At donor " << m << ", " << done << " window searches" << std::endl;
            save(argv[2], best);
        }
    }
    double gain = 0;
    for (int n = 1; n <= max_n; ++n) {
        gain += (original[n] - best[n].side) / std::sqrt(n);
    }
    std::cout << done << " window searches; predicted gain " << std::setprecision(13) << gain << std::endl;
    save(argv[2], best);
}
