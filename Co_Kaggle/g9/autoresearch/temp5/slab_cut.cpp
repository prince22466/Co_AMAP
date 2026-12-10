// Resize a larger packing by deleting interior slabs and joining the surviving rectangles.
#include <bit>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string_view>
#include <tuple>

#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double dilation = 1.0 + 5e-9;
constexpr double seam_gap = 2e-10;
constexpr int words = (max_n + 63) / 64;
using Mask = std::array<std::uint64_t, words>;

struct Cut { double point = 0; int removed = 0; Mask mask{}; };

std::vector<Cut> cuts(const Layout& pose, int axis, double span, double width, int allowance) {
    if (width <= 0) return {Cut{}};
    std::vector<std::pair<double,double>> intervals;
    std::vector<double> events{0.,span-width};
    intervals.reserve(pose.size());
    for (const auto& t : pose) {
        const double value = axis ? t.y : t.x;
        const double lo = value - t.half, hi = value + t.half;
        intervals.emplace_back(lo,hi);
        for (const double event : {hi+seam_gap,lo-width-seam_gap}) {
            if (event > 0 && event < span-width) events.push_back(event);
        }
    }
    std::sort(events.begin(),events.end());
    events.erase(std::unique(events.begin(),events.end()),events.end());
    std::map<Mask,Cut> distinct;
    for (const double point : events) {
        Cut cut;
        cut.point = point;
        for (int i = 0; i < int(intervals.size()); ++i) {
            const auto [lo,hi] = intervals[i];
            if (hi <= point-seam_gap*.5 || lo >= point+width+seam_gap*.5) continue;
            cut.mask[i/64] |= std::uint64_t{1} << (i%64);
            if (++cut.removed > allowance) break;
        }
        if (cut.removed <= allowance) distinct.try_emplace(cut.mask,cut);
    }
    std::vector<Cut> out;
    for (const auto& [_,cut] : distinct) out.push_back(cut);
    std::sort(out.begin(),out.end(),[](auto& a,auto& b) { return a.removed < b.removed; });
    return out;
}

bool feasible(const Layout& pose) {
    for (int i = 0; i < int(pose.size()); ++i) for (int j = 0; j < i; ++j) {
        if (conflict(pose[i],pose[j])) return false;
    }
    return true;
}

Layout join(const Layout& original, const Cut& x, const Cut& y, double dx, double dy) {
    Layout joined;
    for (int i = 0; i < int(original.size()); ++i) {
        if ((x.mask[i/64] | y.mask[i/64]) & (std::uint64_t{1} << (i%64))) continue;
        auto t = original[i];
        if (t.x-t.half >= x.point+dx) t.x -= dx;
        if (t.y-t.half >= y.point+dy) t.y -= dy;
        joined.push_back(t);
    }
    const auto box = bounds(joined);
    for (auto& t : joined) {
        t.x = (t.x-box[0])*dilation;
        t.y = (t.y-box[1])*dilation;
    }
    return joined;
}

struct Trial { std::size_t combinations = 0; Layout pose; };

Trial cut_layout(Layout pose, int target, double box, int near) {
    const auto b = bounds(pose);
    const double w = b[2]-b[0], h = b[3]-b[1];
    const double goal = box/dilation-2e-8;
    const double dx = std::max(w-goal,0.), dy = std::max(h-goal,0.);
    const int allowance = int(pose.size())-target+near;
    for (auto& t : pose) { t.x -= b[0]; t.y -= b[1]; }
    const auto columns = cuts(pose,0,w,dx,allowance), rows = cuts(pose,1,h,dy,allowance);
    Trial result;
    int smallest = allowance+1;
    const int used = (int(pose.size())+63)/64;
    for (const auto& x : columns) {
        if (x.removed >= smallest) break;
        for (const auto& y : rows) {
            if (y.removed >= smallest) break;
            int removed = 0;
            for (int i = 0; i < used; ++i) {
                removed += std::popcount(x.mask[i] | y.mask[i]);
                if (removed >= smallest) break;
            }
            ++result.combinations;
            if (removed >= smallest) continue;
            auto candidate = join(pose,x,y,dx,dy);
            if (int(candidate.size()) != int(pose.size())-removed || side(candidate) > box) {
                throw std::logic_error("Slab count or dimension disagrees with reconstruction");
            }
            smallest = removed;
            result.pose = std::move(candidate);
        }
    }
    return result;
}

void check() {
    Layout grid;
    for (int x = 0; x < 5; ++x) for (int y = 0; y < 5; ++y) {
        grid.push_back(tile(x*1.00001+.5,y*1.00001+.5,0));
    }
    const auto t = cut_layout(grid,16,4.00005,0);
    if (t.pose.size()!=16 || !feasible(t.pose) || side(t.pose)>4.00005) {
        throw std::logic_error("Grid control failed");
    }
    std::cout << "Slab join preserved a feasible 4-by-4 grid\n";
}

struct Selected { int donor; Layout pose; };

auto rank(const Selected& seed) {
    return std::tuple(-int(seed.pose.size()),side(seed.pose),seed.donor);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--check") { check(); return 0; }
    if (argc != 6) {
        std::cerr << "Usage: slab_cut donors.csv targets.tsv trials.csv seeds.txt max_delta\n";
        return 2;
    }
    try {
        const auto layouts = read_layouts(argv[1]);
        std::ifstream targets(argv[2]);
        std::ofstream out(argv[3]), seeds(argv[4]);
        if (!targets || !out || !seeds) throw std::runtime_error("Could not open inputs or outputs");
        const double max_delta = std::stod(argv[5]);
        out << "n,box,donor,donor_side,retained,combinations\n" << std::setprecision(17);
        seeds << std::setprecision(17);
        int n;
        double target;
        while (targets >> n >> target) {
            if (n < 1 || n > max_n || !(target > 0)) throw std::runtime_error("Invalid target");
            for (double box : {target,target+.005,target+.012}) {
                std::vector<Selected> short_list;
                int count = 0;
                std::size_t comparisons = 0;
                for (int m = n+1; m <= max_n; ++m) {
                    if (layouts[m].empty()) continue;
                    const double previous = side(layouts[m]);
                    if (previous > box+max_delta || previous < box) continue;
                    auto result = cut_layout(layouts[m],n,box,3);
                    out << n << ',' << box << ',' << m << ',' << previous << ',' << result.pose.size()
                        << ',' << result.combinations << '\n';
                    comparisons += result.combinations;
                    count = std::max(count,int(result.pose.size()));
                    if (result.pose.empty()) continue;
                    if (int(result.pose.size()) > n) result.pose.resize(n);
                    Selected candidate{m,std::move(result.pose)};
                    if (short_list.size()<8 || rank(candidate)<rank(short_list.back())) {
                        if (!feasible(candidate.pose)) throw std::logic_error("Slab result has overlaps");
                        short_list.push_back(std::move(candidate));
                        std::sort(short_list.begin(),short_list.end(),[](const auto& a,const auto& b) {
                            return rank(a)<rank(b);
                        });
                        if (short_list.size()>8) short_list.pop_back();
                    }
                }
                for (const auto& seed : short_list) {
                    seeds << n << ' ' << box << " slabs_" << seed.donor << ' ' << seed.pose.size() << '\n';
                    for (const auto& t : seed.pose) seeds << t.x << ' ' << t.y << ' ' << t.angle << '\n';
                }
                std::cout << n << " at " << std::setprecision(15) << box << ": " << count
                          << " retained in " << comparisons << " paired cuts\n" << std::flush;
                out.flush();
                seeds.flush();
            }
        }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
