// Recombine dense rectangular crops as independent columns inside a square.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double dilation = 1.0 + 5e-10;
constexpr double pitch = 1.0 + 8e-9;
constexpr double size_unit = 0.001;
constexpr double width_minimum = 1.5;
constexpr double band_limit = 15.0;

struct Crop {
    int donor = 0, symmetry = 0, count = 0;
    double cut_x = 0, cut_y = 0, width = 0, height = 0;
    bool transpose = false;
};

struct Result {
    int capacity = 0, first = 0, second = 0, upright = 0;
};

using Bank = std::array<Layout,max_n+1>;

Layout corner(const Layout& pose, int sym) {
    Layout result;
    result.reserve(pose.size());
    const double sx = (sym & 1) ? -1 : 1;
    const double sy = (sym & 2) ? -1 : 1;
    for (const auto& t : pose) {
        const double x = sx*dilation*t.x, y = sy*dilation*t.y;
        const double a = sx*sy*t.angle;
        result.push_back((sym & 4) ? tile(y,x,-a) : tile(x,y,a));
    }
    const auto box = bounds(result);
    for (auto& t : result) {
        t.x -= box[0];
        t.y -= box[1];
    }
    return result;
}

void inventory(const Bank& donors, std::unordered_map<int,Crop>& catalog) {
    for (int n = 6; n <= max_n; ++n) {
        if (donors[n].empty()) {
            continue;
        }
        for (int sym = 0; sym < 8; ++sym) {
            const auto pose = corner(donors[n],sym);
            std::vector<std::array<double,2>> by_height;
            std::vector<double> widths;
            for (const auto& t : pose) {
                const double right = t.x + t.half;
                by_height.push_back({t.y + t.half,right});
                if (right >= width_minimum && right < band_limit) {
                    widths.push_back(right);
                }
            }
            std::sort(by_height.begin(),by_height.end());
            std::sort(widths.begin(),widths.end());
            for (int x = 0; x < int(widths.size()); ++x) {
                const double w = widths[x];
                const int wb = int(std::ceil((w+1e-11)/size_unit));
                if (x + 1 < int(widths.size()) && widths[x+1] <= wb*size_unit-1e-11) {
                    continue;
                }
                int count = 0;
                for (const auto& [h,right] : by_height) {
                    if (right > w) {
                        continue;
                    }
                    ++count;
                    if (h < width_minimum || count <= int(w+1e-8)*int(h+1e-8)) {
                        continue;
                    }
                    const int hb = int(std::ceil((h+1e-11)/size_unit));
                    const int key = wb*33001 + hb;
                    auto& best = catalog[key];
                    if (count > best.count) {
                        best = {n,sym,count,w,h,wb*size_unit,hb*size_unit,false};
                    }
                }
            }
        }
    }
}

int grid_count(double interval) {
    return std::max(0,int(std::floor((interval + 1e-12)/pitch)));
}

std::vector<Crop> prune(std::vector<Crop> entries) {
    std::sort(entries.begin(),entries.end(),[](const Crop& a, const Crop& b) {
        return std::array<double,3>{a.width,a.height,-double(a.count)} <
               std::array<double,3>{b.width,b.height,-double(b.count)};
    });
    std::array<double,max_n+2> shortest{};
    std::vector<Crop> retained;
    int current_width = -1;
    for (const auto& crop : entries) {
        const int group = grid_count(crop.width);
        if (group != current_width) {
            shortest.fill(std::numeric_limits<double>::infinity());
            current_width = group;
        }
        const int index = max_n+1-crop.count;
        double height = std::numeric_limits<double>::infinity();
        for (int i = index; i > 0; i -= i & -i) {
            height = std::min(height,shortest[i]);
        }
        if (height <= crop.height) {
            continue;
        }
        retained.push_back(crop);
        for (int i = index; i <= max_n+1; i += i & -i) {
            shortest[i] = std::min(shortest[i],crop.height);
        }
    }
    return retained;
}

Result capacity(const std::vector<Crop>& entries, double length, double height) {
    std::vector<double> widths;
    std::vector<int> values, prefix, indexes;
    for (int i = 0; i < int(entries.size()); ++i) {
        const auto& crop = entries[i];
        if (crop.width > length) {
            break;
        }
        if (crop.height <= height) {
            widths.push_back(crop.width);
            indexes.push_back(i);
            values.push_back(crop.count + grid_count(crop.width)*grid_count(height-crop.height));
            prefix.push_back(prefix.empty() || values.back() > values[prefix.back()]
                             ? int(values.size())-1 : prefix.back());
        }
    }
    Result best;
    const int full_height = grid_count(height);
    for (int a = 0; a < int(widths.size()); ++a) {
        const double left = length-widths[a];
        for (int upright = 0; upright <= grid_count(left); ++upright) {
            const auto boundary = std::upper_bound(widths.begin(),widths.end(),left-upright*pitch);
            if (boundary == widths.begin()) {
                continue;
            }
            const int b = prefix[boundary-widths.begin()-1];
            const int total = values[a] + values[b] + upright*full_height;
            if (total > best.capacity) {
                best = {total,indexes[a],indexes[b],upright};
            }
        }
    }
    return best;
}

void grid(Layout& result, double x, double y, int w, int h) {
    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            result.push_back(tile(x+(i+0.5)*pitch,y+(j+0.5)*pitch,0));
        }
    }
}

void place(Layout& result, const Bank& donors, const Crop& crop, double x, double length) {
    if (crop.count == 0) {
        return;
    }
    const int before = int(result.size());
    for (const auto& t : corner(donors[crop.donor],crop.symmetry)) {
        if (t.x + t.half <= crop.cut_x && t.y + t.half <= crop.cut_y) {
            result.push_back(crop.transpose ? tile(x+t.y,t.x,-t.angle) : tile(x+t.x,t.y,t.angle));
        }
    }
    if (int(result.size())-before != crop.count) {
        throw std::runtime_error("Rebuilt crop has a different tile count");
    }
    grid(result,x,crop.height,grid_count(crop.width),grid_count(length-crop.height));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: paired_rectangles reference.csv output.csv [sizes for shared top rows]\n";
        return 2;
    }
    std::array<bool,max_n+1> requested{};
    for (int i = 3; i < argc; ++i) {
        const int n = std::stoi(argv[i]);
        if (n < 30 || n > max_n) {
            throw std::invalid_argument("Requested size is outside [30,1000]");
        }
        requested[n] = true;
    }
    const auto donors = read_layouts(argv[1]);
    std::unordered_map<int,Crop> catalog;
    inventory(donors,catalog);
    std::vector<Crop> entries{{}};
    for (const auto& [key,original] : catalog) {
        entries.push_back(original);
        auto transposed = original;
        std::swap(transposed.width,transposed.height);
        transposed.transpose = true;
        entries.push_back(transposed);
    }
    entries = prune(std::move(entries));
    std::cout << "Rectangular crop inventory " << catalog.size() << " sizes, "
              << entries.size() << " undominated orientations" << std::endl;
    std::ofstream out(argv[2]);
    out << "id,n,square_id,x,y,angle\n" << std::setprecision(17);
    for (int n = 30; n <= max_n; ++n) {
        if (argc > 3 && !requested[n]) {
            continue;
        }
        const double before = donors[n].empty() ? std::ceil(std::sqrt(n)) : side(donors[n]);
        const double target = before-1e-7;
        Result best;
        int kept_rows = 0;
        const int max_rows = argc > 3 ? grid_count(target) - 2 : 0;
        for (int rows = 0; rows <= max_rows; ++rows) {
            const auto trial = capacity(entries,target,target-rows*pitch);
            if (trial.capacity + rows*grid_count(target) > best.capacity + kept_rows*grid_count(target)) {
                kept_rows = rows;
                best = trial;
            }
        }
        const int total = best.capacity + kept_rows*grid_count(target);
        if (total < n) {
            if (n % 100 == 0 || argc > 3) {
                std::cout << "Scanned through " << n << std::endl;
            }
            continue;
        }
        const auto& a = entries[best.first];
        const auto& b = entries[best.second];
        const double cut = target-kept_rows*pitch;
        Layout result;
        place(result,donors,a,0,cut);
        place(result,donors,b,a.width,cut);
        grid(result,a.width+b.width,0,best.upright,grid_count(cut));
        grid(result,0,cut,grid_count(target),kept_rows);
        if (int(result.size()) != total) {
            throw std::runtime_error("Rebuilt packing disagrees with computed capacity");
        }
        result.resize(n);
        if (side(result) >= before - 1e-8) {
            continue;
        }
        for (int i = 0; i < n; ++i) {
            const auto& t = result[i];
            out << n*(n-1)/2+i << ',' << n << ',' << i << ','
                << t.x << ',' << t.y << ',' << t.angle << '\n';
        }
        out.flush();
        std::cout << "Win " << n << ' ' << std::setprecision(13) << before << " -> " << side(result)
                  << " from " << a.donor << " and " << b.donor << " upright " << best.upright
                  << " shared rows " << kept_rows << std::endl;
    }
}
