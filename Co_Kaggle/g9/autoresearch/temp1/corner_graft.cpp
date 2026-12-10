// Compose two corner gadgets using their actual geometry, including shared cells.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <tuple>
#include <vector>

#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr int extent = 24;
constexpr double spacing = 1.0 + 1e-8;

struct Gadget {
    int w, h, extra, source;
    Layout pose;
    Borders bbox;
    double top_left, bottom_right;
};

struct Result {
    double length;
    Layout pose;
};

Layout symmetry(const Layout& pose, int sym) {
    Layout oriented;
    const double sx = sym & 1 ? -1.0 : 1.0, sy = sym & 2 ? -1.0 : 1.0;
    for (const auto& t : pose) {
        double x = sx * t.x, y = sy * t.y, angle = sx * sy * t.angle;
        if (sym & 4) {
            std::swap(x, y);
            angle = -angle;
        }
        oriented.push_back(tile(x, y, angle));
    }
    const auto b = bounds(oriented);
    for (auto& t : oriented) {
        t.x -= b[0];
        t.y -= b[1];
    }
    return oriented;
}

double corner_mass(const Layout& pose, int w, int h, double f, bool top_left) {
    double penalty = 0;
    const double reach = 1 + f;
    for (const auto& t : pose) {
        const double x = top_left ? t.x : (w + f - t.x);
        const double y = top_left ? (h + f - t.y) : t.y;
        const double area_x = std::max(0.0, std::min(reach, x + t.half) -
                                            std::max(0.0, x - t.half));
        const double area_y = std::max(0.0, std::min(reach, y + t.half) -
                                            std::max(0.0, y - t.half));
        penalty += area_x * area_y;
    }
    return penalty;
}

std::vector<Gadget> extract(const std::vector<std::array<Layout, max_n + 1>>& banks, double f) {
    using SatClasses = std::array<std::vector<Gadget>, 3>;
    std::map<std::tuple<int, int, int>, SatClasses> best;
    for (const auto& bank : banks) {
        for (int n = 5; n <= max_n; ++n) {
            if (bank[n].empty()) {
                continue;
            }
            for (int sym = 0; sym < 8; ++sym) {
                const auto pose = symmetry(bank[n], sym);
                std::array<std::array<int, extent + 2>, extent + 2> count{};
                std::vector<std::array<int, 2>> minima;
                for (const auto& t : pose) {
                    const int x = std::max(1, int(std::ceil(t.x + t.half - f + 2e-8)));
                    const int y = std::max(1, int(std::ceil(t.y + t.half - f + 2e-8)));
                    minima.push_back({x, y});
                    if (x <= extent && y <= extent) {
                        ++count[x][y];
                    }
                }
                for (int w = 1; w <= extent; ++w) {
                    for (int h = 1; h <= extent; ++h) {
                        count[w][h] += count[w-1][h] + count[w][h-1] - count[w-1][h-1];
                        const int d = count[w][h] - w*h;
                        if (d < 1) {
                            continue;
                        }
                        Layout core;
                        for (int i = 0; i < int(pose.size()); ++i) {
                            if (minima[i][0] <= w && minima[i][1] <= h) {
                                core.push_back(pose[i]);
                            }
                        }
                        const auto dims = bounds(core);
                        const double m0 = corner_mass(core, w, h, f, true);
                        const double m1 = corner_mass(core, w, h, f, false);
                        const double fullness = std::max(dims[2] - dims[0] - w,
                                                         dims[3] - dims[1] - h);
                        auto& entry = best[{w, h, d}];
                        const auto gadget = Gadget{w, h, d, n, core, dims, m0, m1};
                        const std::array<double, 3> criteria{m0, m1, fullness};
                        for (int i = 0; i < 3; ++i) {
                            if (entry[i].empty()) {
                                entry[i].push_back(gadget);
                            } else {
                                const auto& g = entry[i][0];
                                const std::array<double, 3> old{g.top_left, g.bottom_right,
                                    std::max(g.bbox[2] - g.bbox[0] - w, g.bbox[3] - g.bbox[1] - h)};
                                if (criteria[i] + 1e-8 < old[i]) {
                                    entry[i][0] = gadget;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::vector<Gadget> catalogue;
    for (auto& [key, shape] : best) {
        for (auto& item : shape) {
            if (!item.empty()) {
                catalogue.push_back(std::move(item.front()));
            }
        }
    }
    return catalogue;
}

Layout place(const Gadget& g, double f, int x, int y, int variant) {
    auto corner = g.pose;
    const double w = g.bbox[2] - g.bbox[0];
    const double h = g.bbox[3] - g.bbox[1];
    const double dx = x * spacing - g.bbox[0] + (variant & 1 ? g.w * spacing + f - w : 0);
    const double dy = y * spacing - g.bbox[1] + (variant & 2 ? g.h * spacing + f - h : 0);
    for (auto& t : corner) {
        t.x += dx;
        t.y += dy;
    }
    return corner;
}

bool consistent(const Layout& a, const Layout& b) {
    const auto q = bounds(b);
    for (const auto& t : a) {
        if (t.x + t.half <= q[0] || t.x - t.half >= q[2] ||
            t.y + t.half <= q[1] || t.y - t.half >= q[3]) {
            continue;
        }
        for (const auto& p : b) {
            if (conflict(t, p)) {
                return false;
            }
        }
    }
    return true;
}

Layout fill(const Gadget& a, const Gadget& b, int k, int x0, int y0,
            const Layout& aa, const Layout& bb, double f) {
    Layout result = aa;
    result.insert(result.end(), bb.begin(), bb.end());
    const int top = y0 + b.h;
    const auto a_rect = bounds(aa), b_rect = bounds(bb);
    const auto clear = [](Tile candidate, const Layout& pose, const Borders& box) {
        if (candidate.x + 0.5 <= box[0] || candidate.y + 0.5 <= box[1] ||
            candidate.x - 0.5 >= box[2] || candidate.y - 0.5 >= box[3]) {
            return true;
        }
        return std::none_of(pose.begin(), pose.end(),
                            [&](Tile t) { return conflict(candidate, t); });
    };
    for (int x = 0; x < k; ++x) {
        const int cutoff = x < x0 ? top : y0;
        for (int y = 0; y < k; ++y) {
            if ((x < a.w && y >= k - a.h) ||
                (x >= x0 && x < x0 + b.w && y >= y0 && y < top)) {
                continue;
            }
            const double off = y >= cutoff ? f : 0.0;
            const Tile candidate = tile(0.5 + x * spacing + off, 0.5 + y * spacing + off, 0);
            if (clear(candidate, aa, a_rect) && clear(candidate, bb, b_rect)) {
                result.push_back(candidate);
            }
        }
    }
    return result;
}

void save(const std::string& path, const std::array<Result, max_n + 1>& sizes) {
    std::ofstream out(path);
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    for (int n = 1; n <= max_n; ++n) {
        const auto& pose = sizes[n].pose;
        for (int i = 0; i < int(pose.size()); ++i) {
            const auto& t = pose[i];
            out << n * (n - 1) / 2 + i << ',' << n << ',' << i << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: corner_graft output.csv baseline.csv [donors.csv ...]\n";
        return 2;
    }
    std::vector<std::array<Layout, max_n + 1>> banks;
    for (int i = 2; i < argc; ++i) {
        banks.push_back(read_layouts(argv[i]));
    }
    std::array<Result, max_n + 1> best;
    std::array<double, max_n + 1> original{};
    for (int n = 1; n <= max_n; ++n) {
        const auto& baseline = banks.front()[n];
        const double grid = std::ceil(std::sqrt(n));
        original[n] = baseline.empty() ? grid : std::min(grid, side(baseline));
        best[n].length = original[n];
    }
    for (double f : {0.497, 0.509, 0.521, 0.535535, 0.547, 0.565, 0.589, 0.605,
                     0.630, 0.650, 0.675, 0.701, 0.724, 0.749, 0.780, 0.810}) {
        const auto bank = extract(banks, f);
        std::size_t trials = 0;
        for (const auto& a : bank) {
            for (const auto& b : bank) {
                for (const int dx : {-1, 0, 1}) {
                    for (const int dy : {-1, 0, 1}) {
                        const int minimum = std::max(a.w + b.w + dx, a.h + b.h + dy);
                        const int surplus = a.extra + b.extra + (dx < 0 && dy < 0 ? 1 : 0);
                        if (minimum > 31 || a.w + dx < 1 || b.h + dy < 1) {
                            continue;
                        }
                        const auto aa = place(a, f, 0, b.h + dy, 0);
                        for (int k = minimum; k <= 31; ++k) {
                            const int capacity = std::min(max_n, k*k + surplus);
                            const double upper = k*spacing + f;
                            if (upper + 5e-8 >= best[capacity].length) {
                                continue;
                            }
                            const int x0 = a.w + dx, y0 = k - a.h - b.h - dy;
                            bool found = false;
                            for (int mode1 = 0; mode1 < 4 && !found; ++mode1) {
                                const auto top = mode1 == 0 ? aa : place(a, f, 0, b.h + dy, mode1);
                                for (int mode2 = 0; mode2 < 4; ++mode2) {
                                    const auto lower = place(b, f, x0, 0, mode2);
                                    ++trials;
                                    if (!consistent(top, lower)) {
                                        continue;
                                    }
                                    auto below = lower;
                                    auto above = top;
                                    for (auto& t : below) { t.y += y0 * spacing; }
                                    for (auto& t : above) { t.y += y0 * spacing; }
                                    auto merged = fill(a, b, k, x0, y0, above, below, f);
                                    for (int n = std::min(capacity, int(merged.size())); n > k*k; --n) {
                                        if (upper + 5e-8 >= best[n].length) {
                                            break;
                                        }
                                        Layout subset(merged.begin(), merged.begin() + n);
                                        const double length = side(subset);
                                        found = true;
                                        std::cout << n << ',' << a.source << ',' << b.source << ',' << dx << ','
                                                  << dy << ',' << std::setprecision(13) << best[n].length << ','
                                                  << length << '\n';
                                        best[n] = {length, std::move(subset)};
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        double gain = 0;
        for (int n = 1; n <= max_n; ++n) {
            gain += (original[n] - best[n].length) / std::sqrt(n);
        }
        std::cout << "f=" << f << ", " << bank.size() << " gadgets, " << trials
                  << " pair trials, cumulative score gain " << std::setprecision(10) << gain << std::endl;
        save(argv[1], best);
    }
}
