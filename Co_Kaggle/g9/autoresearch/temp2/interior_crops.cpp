// Find dense rectangular crops and join two on an offset-grid staircase.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

#include "crop_windows.hpp"

namespace {
using namespace packing;
constexpr int max_dim = 16;
constexpr double margin = 1e-8;

struct Crop {
    int donor = 0;
    double slack = 1;
    Layout pose;
};

using Catalog = std::array<std::array<Crop, max_dim + 1>, max_dim + 1>;

void inspect(const Layout& pose, const CropEdges& edges, int donor, int w, int h, double f, Crop& best) {
    const double width = w + f - margin, height = h + f - margin;
    const int minimum = std::max(w * h + 1, int(best.pose.size()));
    if (std::min(donor, int(width * height)) < minimum) return;

    visit_crop_windows(edges, width, height, [&](int count, double x, double y) {
        if (count < std::max(minimum, int(best.pose.size()))) return;
        auto part = extract_crop(pose, edges, x, y, width, height);
        const auto box = bounds(part);
        const double slack = std::max({0.0, box[2] - box[0] - w, box[3] - box[1] - h});
        if (part.size() < best.pose.size() || (part.size() == best.pose.size() && slack >= best.slack)) return;
        for (auto& t : part) {
            t.x -= box[0];
            t.y -= box[1];
        }
        best = {donor, slack, std::move(part)};
    });
}

Catalog inventory(const std::array<Layout, max_n + 1>& layouts, double f, int donors_per_width) {
    std::array<std::vector<std::pair<double, int>>, 32> ranked;
    for (int n = 1; n <= max_n; ++n) {
        const auto& pose = layouts[n];
        if (pose.empty()) continue;
        const double s = side(pose);
        const int k = int(std::floor(s));
        if (k < 3 || k >= int(ranked.size()) || n <= k * k ||
            std::none_of(pose.begin(), pose.end(), [](const Tile& t) {
                return std::abs(std::remainder(t.angle, pi / 2)) > 1e-3;
            })) continue;
        ranked[k].emplace_back(n / (s * s), n);
    }

    Catalog bank;
    int donor_count = 0;
    for (auto& row : ranked) {
        std::sort(row.rbegin(), row.rend());
        for (int j = 0; j < std::min(int(row.size()), donors_per_width); ++j) {
            const int donor = row[j].second;
            const auto& pose = layouts[donor];
            const auto box = bounds(pose);
            const CropEdges edges(pose);
            for (int w = 3; w <= std::min(max_dim, int(std::ceil(box[2] - box[0]))); ++w) {
                for (int h = 3; h <= std::min(max_dim, int(std::ceil(box[3] - box[1]))); ++h) {
                    inspect(pose, edges, donor, w, h, f, bank[w][h]);
                }
            }
            ++donor_count;
        }
    }
    int dense = 0;
    for (const auto& row : bank) for (const auto& crop : row) dense += crop.donor != 0;
    std::cerr << "slack " << f << ", searched " << donor_count << " donor layouts, " << dense
              << " profitable dimensions\n";
    return bank;
}

Layout compose(const Crop& a, const Crop& b, int w, int h, int u, int v, int k, int bx, int by) {
    const double f = std::max(a.slack, b.slack);
    const int first_y = k - h, second_x = w + bx, second_y = first_y - v - by;
    Layout pose;
    for (int x = 0; x < k; ++x) {
        const int cut = x >= second_x && b.donor ? second_y : first_y;
        for (int y = 0; y < k; ++y) {
            if ((x < w && y >= first_y) || (x >= second_x && x < second_x + u &&
                y >= second_y && y < second_y + v)) continue;
            const double shift = y >= cut ? f : 0;
            pose.push_back(tile(x + 0.5 + shift, y + 0.5 + shift, 0));
        }
    }
    for (const auto& t : a.pose) pose.push_back(tile(t.x, t.y + first_y, t.angle));
    for (const auto& t : b.pose) pose.push_back(tile(t.x + second_x, t.y + second_y, t.angle));
    for (auto& t : pose) {
        t.x *= 1 + margin;
        t.y *= 1 + margin;
    }
    return pose;
}

void search(const Catalog& bank, const std::array<double, max_n + 1>& sides,
            std::array<Layout, max_n + 1>& winners, double f) {
    const Crop empty{0, 0, {}};
    for (int w = 3; w <= max_dim; ++w) for (int h = 3; h <= max_dim; ++h) {
        const auto& a = bank[w][h];
        if (a.pose.empty()) continue;
        const int da = int(a.pose.size()) - w * h;
        for (int u = 0; u <= max_dim; ++u) for (int v = 0; v <= max_dim; ++v) {
            if ((u < 3 || v < 3) && (u != 0 || v != 0)) continue;
            const auto& b = u ? bank[u][v] : empty;
            if (u && b.pose.empty()) continue;
            const int d = da + int(b.pose.size()) - u * v;
            for (int bx = 0; bx <= int(u > 0); ++bx) {
                const int by = int(u > 0) - bx;
                for (int k = std::max(w + u + bx, h + v + by); k * k + d <= max_n; ++k) {
                    const double estimate = k + std::max(a.slack, b.slack);
                    for (int n = k * k + 1; n <= k * k + d; ++n) {
                        if (estimate >= sides[n] - margin ||
                            (!winners[n].empty() && estimate >= side(winners[n]) - margin)) continue;
                        auto pose = compose(a, b, w, h, u, v, k, bx, by);
                        pose.resize(n);
                        const double s = side(pose);
                        bool valid = true;
                        for (int i = 0; valid && i < n; ++i) for (int j = 0; valid && j < i; ++j) {
                            valid = !conflict(pose[i], pose[j]);
                        }
                        std::cout << n << ',' << sides[n] << ',' << s << ',' << valid << ',' << f << ','
                                  << a.donor << ',' << w << ',' << h << ',' << b.donor << ',' << u << ',' << v << '\n';
                        if (valid && s < sides[n] - margin &&
                            (winners[n].empty() || s < side(winners[n]) - margin)) {
                            winners[n] = std::move(pose);
                        }
                    }
                }
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: interior_crops donors.csv sides.tsv candidate.csv donors_per_width slack...\n";
        return 2;
    }
    const auto layouts = read_layouts(argv[1]);
    std::ifstream input(argv[2]);
    if (!input) throw std::runtime_error("Unable to read reference sides");
    std::array<double, max_n + 1> sides;
    sides.fill(0);
    int n = 0;
    double s = 0;
    while (input >> n >> s) sides.at(n) = s;

    std::array<Layout, max_n + 1> winners;
    std::cout << std::setprecision(14) << "n,old_side,side,valid,slack,donor_a,w,h,donor_b,u,v\n";
    for (int arg = 5; arg < argc; ++arg) {
        const double f = std::stod(argv[arg]);
        const auto bank = inventory(layouts, f, std::stoi(argv[4]));
        search(bank, sides, winners, f);
        std::cout << std::flush;
    }

    std::ofstream out(argv[3]);
    if (!out) throw std::runtime_error("Unable to write candidates");
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(16);
    for (int n = 1; n <= max_n; ++n) {
        for (int i = 0; i < int(winners[n].size()); ++i) {
            const auto& t = winners[n][i];
            out << n * (n - 1) / 2 + i << ',' << n << ',' << i << ',' << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
    return 0;
}
