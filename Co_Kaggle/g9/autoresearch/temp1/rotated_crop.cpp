// Search smaller square windows in globally rotated donor packings.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double dilation = 1.0 + 3e-10;
constexpr double minimum_gain = 1e-7;

struct Edge {
    double coordinate;
    int tile;
};

struct Axis {
    std::vector<Edge> starts, ends;

    Axis(const Layout& pose, bool vertical) {
        for (int i = 0; i < int(pose.size()); ++i) {
            const auto& t = pose[i];
            const double center = vertical ? t.y : t.x;
            starts.push_back({center-t.half,i});
            ends.push_back({center+t.half,i});
        }
        const auto by_coordinate = [](const Edge& a, const Edge& b) {
            return a.coordinate < b.coordinate;
        };
        std::sort(starts.begin(),starts.end(),by_coordinate);
        std::sort(ends.begin(),ends.end(),by_coordinate);
    }
};

using Omitted = std::vector<int>;

std::vector<Omitted> positions(const Axis& axis, double length, int allowed) {
    std::vector<Omitted> options;
    for (auto anchor = axis.starts.begin(); anchor-axis.starts.begin() <= allowed; ++anchor) {
        if (anchor > axis.starts.begin() && anchor->coordinate == (anchor-1)->coordinate) {
            continue;
        }
        const double wall = anchor->coordinate + length;
        auto right = std::upper_bound(axis.ends.begin(),axis.ends.end(),wall,
                                      [](double x, const Edge& edge) { return x < edge.coordinate; });
        const auto lost = (anchor-axis.starts.begin()) + (axis.ends.end()-right);
        if (lost > allowed) {
            continue;
        }
        Omitted excluded;
        excluded.reserve(lost);
        for (auto it = axis.starts.begin(); it != anchor; ++it) {
            excluded.push_back(it->tile);
        }
        for (auto it = right; it != axis.ends.end(); ++it) {
            excluded.push_back(it->tile);
        }
        std::sort(excluded.begin(),excluded.end());
        options.push_back(std::move(excluded));
    }
    return options;
}

Layout rotate(const Layout& pose, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    Layout result;
    result.reserve(pose.size());
    for (const auto& t : pose) {
        const double x = dilation * (c*t.x-s*t.y), y = dilation * (s*t.x+c*t.y);
        result.push_back(tile(x,y,t.angle+angle));
    }
    return result;
}

struct Best {
    double length;
    Layout pose;
};

void narrow_window(const Layout& rotated, const Axis& x, const Axis& y, int n, Best& best) {
    const int allowed = int(rotated.size())-n;
    const double target = best.length-minimum_gain;
    const auto columns = positions(x,target,allowed);
    if (columns.empty()) {
        return;
    }
    const auto rows = positions(y,target,allowed);
    for (const auto& a : columns) {
        for (const auto& b : rows) {
            Omitted both;
            std::set_union(a.begin(),a.end(),b.begin(),b.end(),std::back_inserter(both));
            if (int(both.size()) > allowed) {
                continue;
            }
            Layout result;
            result.reserve(n);
            for (int i = 0; i < int(rotated.size()) && int(result.size()) < n; ++i) {
                if (!std::binary_search(both.begin(),both.end(),i)) {
                    result.push_back(rotated[i]);
                }
            }
            const double length = side(result);
            if (length < best.length-minimum_gain) {
                best = {length,std::move(result)};
            }
        }
    }
}

void write(const std::string& path, const std::array<Best,max_n+1>& winners) {
    std::ofstream out(path);
    out << "id,n,square_id,x,y,angle\n" << std::setprecision(17);
    for (int n = 1; n <= max_n; ++n) {
        const auto& pose = winners[n].pose;
        for (int i = 0; i < int(pose.size()); ++i) {
            const auto& t = pose[i];
            out << n*(n-1)/2+i << ',' << n << ',' << i << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: rotated_crop reference.csv output.csv max_omissions [donors...]\n";
        return 2;
    }
    const int losses = std::stoi(argv[3]);
    if (losses < 1) {
        throw std::invalid_argument("Need a positive maximum number of omitted tiles");
    }
    std::vector<std::array<Layout,max_n+1>> banks;
    banks.push_back(read_layouts(argv[1]));
    for (int arg = 4; arg < argc; ++arg) {
        banks.push_back(read_layouts(argv[arg]));
    }
    std::array<Best,max_n+1> winners;
    std::array<double,max_n+1> reference{};
    for (int n = 1; n <= max_n; ++n) {
        const auto& base = banks[0][n];
        reference[n] = base.empty() ? std::ceil(std::sqrt(n)) : side(base);
        winners[n].length = reference[n];
    }
    std::vector<double> angles{0};
    for (int i = 1; i <= 160; ++i) {
        const double value = 0.000006 * std::pow(1.075,i-1);
        if (value > 0.3) {
            break;
        }
        angles.insert(angles.end(),{value,-value});
    }
    long long trials = 0;
    for (int b = 0; b < int(banks.size()); ++b) {
        for (int m = 5; m <= max_n; ++m) {
            const auto& donor = banks[b][m];
            if (donor.empty()) {
                continue;
            }
            if (b && !banks[0][m].empty() && std::abs(side(donor)-reference[m]) < 2e-6) {
                continue;
            }
            for (double angle : angles) {
                auto rotated = rotate(donor,angle);
                const Axis x(rotated,false), y(rotated,true);
                for (int n = m-1; n >= std::max(3,m-losses); --n) {
                    narrow_window(rotated,x,y,n,winners[n]);
                    ++trials;
                }
            }
        }
        double gain = 0;
        int improved = 0;
        for (int n = 1; n <= max_n; ++n) {
            improved += !winners[n].pose.empty();
            gain += (reference[n]-winners[n].length)/std::sqrt(n);
        }
        std::cout << "bank " << b << " cases " << trials << " candidates " << improved
                  << " geometric gain " << std::setprecision(12) << gain << std::endl;
    }
    write(argv[2],winners);
}
