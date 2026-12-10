// Lengthen a diagonal packing by matching two overlapping smaller packings.
// The uncovered opposite corners each receive an upright square grid.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double spacing = 1.0 + 1e-8;

struct BinIndex {
    const Layout& tiles;
    int bins;
    std::vector<int> head, next;

    BinIndex(const Layout& pose, double length)
        : tiles(pose), bins(int(length / distance_limit) + 1), head(bins*bins,-1),
          next(pose.size(),-1) {
        for (int j = 0; j < int(tiles.size()); ++j) {
            const int position = index(tiles[j].y) * bins + index(tiles[j].x);
            next[j] = head[position];
            head[position] = j;
        }
    }

    int index(double x) const {
        return std::clamp(int(x / distance_limit), 0, bins - 1);
    }

    std::vector<Edges> graph(const Layout& other) const {
        std::vector<Edges> result(other.size());
        for (int i = 0; i < int(other.size()); ++i) {
            const auto& t = other[i];
            const int x = index(t.x), y = index(t.y);
            for (int r = std::max(0,y-1); r <= std::min(bins-1,y+1); ++r) {
                for (int c = std::max(0,x-1); c <= std::min(bins-1,x+1); ++c) {
                    for (int j = head[r*bins + c]; j >= 0; j = next[j]) {
                        if (conflict(t, tiles[j])) {
                            auto& e = result[i];
                            if (e.count >= int(e.indexes.size())) {
                                throw std::runtime_error("Unexpected tile conflict degree");
                            }
                            e.indexes[e.count++] = j;
                        }
                    }
                }
            }
        }
        return result;
    }
};

struct Shape {
    Layout pose;
    double w,h;
    int n;
    int source;
    int orientation;
};

Shape transform(const Layout& pose, int sym, int source) {
    const double vx = (sym & 1) ? -1 : 1, vy = (sym & 2) ? -1 : 1;
    Layout changed;
    changed.reserve(pose.size());
    for (const auto& t : pose) {
        const double x = vx*t.x, y = vy*t.y, angle = vx*vy*t.angle;
        changed.push_back((sym & 4) ? tile(y,x,-angle) : tile(x,y,angle));
    }
    const auto box = bounds(changed);
    for (auto& t : changed) {
        t.x -= box[0];
        t.y -= box[1];
    }
    return {std::move(changed),box[2]-box[0],box[3]-box[1],int(pose.size()),source,sym};
}

Layout place(const Shape& shape, double dx, double dy) {
    auto result = shape.pose;
    for (auto& t : result) {
        t.x += dx;
        t.y += dy;
    }
    return result;
}

struct Winner {
    double length = 100;
    Layout pose;
};

void save(const std::string& path, const std::array<Winner, max_n+1>& winners) {
    std::ofstream out(path);
    out << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(15);
    for (int n = 1; n <= max_n; ++n) {
        for (int i = 0; i < int(winners[n].pose.size()); ++i) {
            const auto& t = winners[n].pose[i];
            out << n*(n-1)/2+i << ',' << n << ',' << i << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}

int earliest_win(double upper, int k, int upper_count, const std::array<Winner,max_n+1>& winners) {
    for (int n = k*k+1; n <= std::min({(k+1)*(k+1)-1, max_n, upper_count}); ++n) {
        if (upper + 4e-8 < winners[n].length) {
            return n;
        }
    }
    return 0;
}

void try_extension(const Shape& a, const Shape& b, int k, int extension, double padding,
                   bool varied, std::array<Winner,max_n+1>& winners, unsigned long long& trials,
                   int& best_surplus) {
    const double core = std::max({a.w,a.h,b.w,b.h});
    const double step = extension*spacing;
    const double upper = core + step + padding;
    const int added = 2*extension*extension;
    const int target_k = k+extension;
    const int needed = earliest_win(upper,target_k,a.n+b.n+added,winners);
    if (!needed) {
        return;
    }
    const Layout a_pose = place(a,0,0);
    const BinIndex index(a_pose,upper);
    const std::vector<double> fractions = varied ? std::vector<double>{0,0.5,1} : std::vector<double>{1};
    for (double fx : fractions) {
        for (double fy : fractions) {
            const double b_x = step + fx*(core+padding-b.w);
            const double b_y = step + fy*(core+padding-b.h);
            const auto b_pose = place(b,b_x,b_y);
            const auto edges = index.graph(b_pose);
            Matching matching(edges,a.n);
            const int capacity = a.n+b.n+added-matching.solve(a.n+b.n+added-needed+1);
            ++trials;
            best_surplus = std::max(best_surplus,capacity-target_k*target_k);
            if (capacity < needed) {
                continue;
            }
            auto merged = matching.independent_set(b_pose,a_pose);
            for (int i = 0; i < extension; ++i) {
                for (int j = 0; j < extension; ++j) {
                    const double x = 0.5+i*spacing, y = 0.5+j*spacing;
                    merged.push_back(tile(x,y+core+padding,0));
                    merged.push_back(tile(x+core+padding,y,0));
                }
            }
            if (int(merged.size()) != capacity) {
                throw std::runtime_error("Matched count differs from the layout size");
            }
            for (auto& t : merged) {
                // Open round-trip clearance inside the original packings.
                t.x *= 1.0 + 3e-10;
                t.y *= 1.0 + 3e-10;
            }
            for (int n = std::min({capacity,max_n,(target_k+1)*(target_k+1)-1});
                 n >= needed; --n) {
                Layout result(merged.begin(),merged.begin()+n);
                const double length = side(result);
                if (length + 4e-8 < winners[n].length) {
                    std::cout << "win," << n << ',' << a.n << ',' << b.n << ',' << extension
                              << ',' << std::setprecision(14) << winners[n].length << ',' << length
                              << ',' << a.source << ',' << b.source << ',' << a.orientation << ','
                              << b.orientation << ',' << fx << ',' << fy << ',' << padding << '\n';
                    winners[n] = {length,std::move(result)};
                }
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: diagonal_extension baseline.csv output.csv k_low k_high mode [donors.csv ...]\n";
        return 2;
    }
    std::vector<std::array<Layout,max_n+1>> banks;
    banks.push_back(read_layouts(argv[1]));
    for (int i = 6; i < argc; ++i) {
        banks.push_back(read_layouts(argv[i]));
    }
    std::array<Winner,max_n+1> winners;
    std::array<double,max_n+1> original{};
    for (int n = 1; n <= max_n; ++n) {
        const double ceiling = std::ceil(std::sqrt(n));
        original[n] = banks[0][n].empty() ? ceiling : std::min(ceiling,side(banks[0][n]));
        winners[n].length = original[n];
    }
    const int mode = std::stoi(argv[5]);
    unsigned long long trials = 0;
    for (int k = std::stoi(argv[3]); k <= std::stoi(argv[4]); ++k) {
        std::vector<std::vector<Shape>> available;
        int best_surplus = -1000;
        for (int j = 0; j < int(banks.size()); ++j) {
            for (int n = k*k+1; n < std::min((k+1)*(k+1),max_n+1); ++n) {
                const auto& pose = banks[j][n];
                if (pose.empty() || side(pose) >= k+1-1e-7) {
                    continue;
                }
                if (j != 0 && !banks[0][n].empty() && std::abs(side(pose) - side(banks[0][n])) < 2e-6) {
                    continue;
                }
                std::vector<Shape> variants;
                for (int sym = 0; sym < 8; ++sym) {
                    variants.push_back(transform(pose,sym,j));
                }
                available.push_back(std::move(variants));
            }
        }
        for (const auto& aa : available) {
            for (const auto& bb : available) {
                if (std::abs(aa[0].n-bb[0].n) > 10 || (mode == 0 && &aa != &bb)) {
                    continue;
                }
                for (const int flip : {0, 1}) {
                    for (const auto& b : bb) {
                        for (int extension = 1; extension <= std::min(k,31-k); ++extension) {
                            try_extension(aa[flip],b,k,extension,0,mode > 0,winners,trials,best_surplus);
                        }
                    }
                }
            }
        }
        double gain = 0;
        for (int n = 1; n <= max_n; ++n) {
            gain += (original[n]-winners[n].length)/std::sqrt(n);
        }
        std::cout << "band " << k << ", " << available.size() << " donors, " << trials
                  << " layouts checked, maximum reported surplus " << best_surplus
                  << ", score gain " << std::setprecision(13) << gain << std::endl;
    }
    save(argv[2],winners);
}
