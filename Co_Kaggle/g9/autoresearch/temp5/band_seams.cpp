// Compress larger packings along seams that can follow individual squares.
#include <iomanip>
#include <iostream>
#include <map>
#include <string_view>
#include <tuple>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double dilation = 1.0 + 8e-9;
constexpr double wall_gap = 2e-8;
constexpr int grid_width = 40;

double coordinate(const Tile& t, int axis) { return axis ? t.y : t.x; }
double& coordinate(Tile& t, int axis) { return axis ? t.y : t.x; }

Layout normalize(Layout pose) {
    const auto box = bounds(pose);
    for (auto& t : pose) {
        t.x = (t.x - box[0]) * dilation + wall_gap;
        t.y = (t.y - box[1]) * dilation + wall_gap;
    }
    return pose;
}

bool feasible(const Layout& pose) {
    for (int i = 0; i < int(pose.size()); ++i) {
        for (int j = 0; j < i; ++j) {
            if (conflict(pose[i],pose[j])) return false;
        }
    }
    return true;
}

struct Copies { Layout fixed, moved; };

Copies copies(const Layout& pose, int axis, double box, double shift, double transverse) {
    Copies result;
    const auto inside = [axis,box](const Tile& t) {
        const double center = coordinate(t,axis);
        return center - t.half >= wall_gap * .7 && center + t.half <= box - wall_gap * .7;
    };
    for (auto t : pose) {
        coordinate(t,1-axis) += std::max(0.,-transverse);
        if (inside(t)) result.fixed.push_back(t);
        coordinate(t,axis) -= shift;
        coordinate(t,1-axis) += transverse;
        if (inside(t)) result.moved.push_back(t);
    }
    return result;
}

struct TileIndex {
    std::array<std::vector<int>, grid_width * grid_width> cells;

    explicit TileIndex(const Layout& pose) {
        for (int i = 0; i < int(pose.size()); ++i) {
            const auto& t = pose[i];
            if (t.x < 0 || t.y < 0 || t.x >= grid_width || t.y >= grid_width) {
                throw std::logic_error("Packing falls outside the seam index");
            }
            cells[int(t.y) * grid_width + int(t.x)].push_back(i);
        }
    }

    Edges edges(const Tile& t, const Layout& others) const {
        Edges links;
        const int right = std::min(grid_width - 1, int(t.x + distance_limit));
        const int top = std::min(grid_width - 1, int(t.y + distance_limit));
        for (int y = std::max(0, int(t.y - distance_limit)); y <= top; ++y) {
            for (int x = std::max(0, int(t.x - distance_limit)); x <= right; ++x) {
                for (int j : cells[y * grid_width + x]) {
                    if (!conflict(t, others[j])) continue;
                    if (links.count == int(links.indexes.size())) {
                        throw std::logic_error("Too many cross-seam conflicts");
                    }
                    links.indexes[links.count++] = j;
                }
            }
        }
        return links;
    }
};

Layout best_union(const Layout& first, const Layout& second) {
    const TileIndex index(second);
    std::vector<Edges> graph;
    graph.reserve(first.size());
    for (const auto& t : first) graph.push_back(index.edges(t,second));
    Matching match(graph,int(second.size()));
    const int count = match.solve(int(first.size() + second.size() + 1));
    auto kept = match.independent_set(first,second);
    if (kept.size() != first.size() + second.size() - count) {
        throw std::logic_error("Seam count does not match the bipartite optimum");
    }
    return kept;
}

std::vector<double> shifts(double need) {
    std::vector<double> candidates{need,need-.055,need-.016,need+.016,need+.055,
                                   std::floor(need),std::ceil(need)*dilation};
    std::sort(candidates.begin(),candidates.end());
    candidates.erase(std::unique(candidates.begin(),candidates.end(),[](double a,double b) {
        return b-a < 1e-7;
    }),candidates.end());
    std::erase_if(candidates,[](double raw) { return raw <= 1e-7; });
    return candidates;
}

std::vector<std::pair<double,double>> slanted_shifts(const Layout& pose,int axis,double need) {
    std::map<int,std::pair<int,double>> histogram;
    for (const auto& t : pose) {
        const double angle = std::remainder(t.angle,pi/2);
        if (std::abs(angle)<.053) continue;
        auto& [count,sum] = histogram[int(std::lround(angle/.016))];
        ++count;
        sum += angle;
    }
    std::vector<std::pair<int,double>> directions;
    for (const auto& [_,stats] : histogram) directions.push_back(stats);
    std::sort(directions.rbegin(),directions.rend());
    std::vector<std::pair<double,double>> options;
    for (int k = 0; k < int(std::min(std::size_t(2),directions.size())); ++k) {
        const auto [count,sum] = directions[k];
        const double a = sum/count, c = std::cos(a), s = std::sin(a);
        for (int u = -5; u <= 5; ++u) for (int v = -5; v <= 5; ++v) {
            const double x = (u*c - v*s)*dilation, y = (u*s + v*c)*dilation;
            const double shift = axis ? y : x, transverse = axis ? -x : -y;
            if (shift <= 0. || std::abs(shift-need) > .18 ||
                std::abs(transverse) < .024 || std::abs(transverse) > .78) continue;
            options.emplace_back(shift,transverse);
        }
    }
    std::sort(options.begin(),options.end());
    options.erase(std::unique(options.begin(),options.end(),[](auto a,auto b) {
        return std::abs(a.first-b.first)<1e-6 && std::abs(a.second-b.second)<1e-6;
    }),options.end());
    return options;
}

struct Sliced { Layout pose; double shift, transverse; bool moved_priority; };

std::vector<Sliced> slice(const Layout& pose,int axis,double box,bool oblique = false) {
    if (pose.empty()) return {{pose,0.,0.,false}};
    const auto limits = bounds(pose);
    const double need = limits[axis+2] - box + wall_gap;
    if (need <= 0.) return {{pose,0.,0.,false}};
    std::vector<Sliced> alternatives;
    auto options = oblique ? slanted_shifts(pose,axis,need) : std::vector<std::pair<double,double>>{};
    if (!oblique) for (double shift : shifts(need)) options.emplace_back(shift,0.);
    for (const auto& [shift,transverse] : options) {
        auto [left,right] = copies(pose,axis,box,shift,transverse);
        for (bool reverse : {false,true}) {
            auto packed = reverse ? best_union(right,left) : best_union(left,right);
            if (oblique && !packed.empty()) {
                const double excess = bounds(packed)[1-axis]-wall_gap;
                for (auto& t : packed) coordinate(t,1-axis) -= excess;
            }
            alternatives.push_back({std::move(packed),shift,transverse,reverse});
        }
    }
    return alternatives;
}

struct Proposal {
    int donor = 0, order = 0;
    double box = 0., first_shift = 0., second_shift = 0., first_transverse = 0.;
    bool first_priority = false, second_priority = false;
    Layout pose;
};

auto rank(const Proposal& shot) {
    return std::tuple(-int(shot.pose.size()),side(shot.pose));
}

struct Trial { std::size_t plans = 0; Proposal best; };

Trial solve(const Layout& pose, int donor, double box, bool oblique = false) {
    Trial result;
    for (int first_axis : {0,1}) {
        for (const auto& first : slice(pose,first_axis,box,oblique)) {
            for (auto second : slice(first.pose,1-first_axis,box)) {
                ++result.plans;
                const auto& known = result.best.pose;
                if (second.pose.size() < known.size()) continue;
                if (second.pose.size() == known.size() && side(second.pose) >= side(known)) continue;
                result.best = {donor,first_axis,box,first.shift,second.shift,first.transverse,first.moved_priority,
                               second.moved_priority,std::move(second.pose)};
            }
        }
    }
    return result;
}

void check() {
    Layout grid;
    for (int x = 0; x < 5; ++x) for (int y = 0; y < 5; ++y) {
        grid.push_back(tile(x*1.00002+.5,y*1.00002+.5,0));
    }
    const auto control = solve(normalize(grid),25,4.0002);
    if (control.best.pose.size() != 16 || side(control.best.pose)>4.0002 ||
        !feasible(control.best.pose)) throw std::logic_error("Two-axis grid control failed");
    const Layout a{tile(.5,.5,0),tile(1.5001,.5,0),tile(2.5002,.5,0)};
    const Layout b{tile(.65,.5,0),tile(1.6501,.5,0),tile(2.6502,.5,0)};
    int best = 0;
    for (unsigned mask = 0; mask < 64; ++mask) {
        Layout group;
        for (unsigned i = 0; i < 6; ++i) {
            if (mask & (1u << i)) group.push_back(i < 3 ? a[i] : b[i-3]);
        }
        if (feasible(group)) best = std::max(best,int(group.size()));
    }
    if (int(best_union(a,b).size()) != best || int(best_union(b,a).size()) != best) {
        throw std::logic_error("Seam match disagrees with exhaustive enumeration");
    }
    constexpr double angle = .21;
    for (auto& t : grid) {
        t = tile(t.x*std::cos(angle)-t.y*std::sin(angle),
                 t.x*std::sin(angle)+t.y*std::cos(angle),angle);
    }
    const auto oblique = solve(normalize(grid),25,4.76,true);
    if (oblique.plans == 0 || oblique.best.pose.empty() || !feasible(oblique.best.pose) ||
        side(oblique.best.pose)>4.76) throw std::logic_error("Oblique seam control failed");
    std::cout << "Seam matching, two-axis grid and oblique controls passed\n";
}

void write(std::ostream& out,const Proposal& trial,int n,const std::string& tag) {
    out << n << ' ' << trial.box << ' ' << tag << ' ' << trial.pose.size() << '\n';
    for (const auto& t : trial.pose) out << t.x << ' ' << t.y << ' ' << t.angle << '\n';
}
} // namespace

int main(int argc,char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--check") { check(); return 0; }
    if (argc != 7 && (argc != 8 || std::string_view(argv[7]) != "oblique")) {
        std::cerr << "Usage: band_seams layouts.csv n published_side max_extra trials.csv seeds.txt [oblique]\n";
        return 2;
    }
    const int n = std::stoi(argv[2]);
    const double target = std::stod(argv[3]), max_extra = std::stod(argv[4]);
    const bool oblique = argc == 8;
    if (n < 1 || n > max_n || !(target > 2. && target <= 33.) || !(max_extra > 0. && max_extra < 5.)) {
        throw std::runtime_error("Invalid experiment bounds");
    }
    const auto layouts = read_layouts(argv[1]);
    std::ofstream out(argv[5]), seeds(argv[6]);
    if (!out || !seeds) throw std::runtime_error("Unable to create seam experiment log");
    out << "n,donor,donor_side,box,plans,count,side,first_axis,first_shift,second_shift,first_priority,second_priority,first_transverse\n"
        << std::setprecision(16);
    seeds << std::setprecision(16);
    for (const double margin : {-5e-7,.005,.015}) {
        const double box = target+margin;
        std::vector<Proposal> best;
        int donors = 0;
        std::size_t plans = 0;
        for (int m = n; m <= max_n; ++m) {
            if (layouts[m].empty()) continue;
            const double original_side = side(layouts[m]);
            if (original_side > target+max_extra || original_side < box) continue;
            const auto run = solve(normalize(layouts[m]),m,box,oblique);
            const auto& trial = run.best;
            if (trial.pose.empty()) continue;
            out << n << ',' << m << ',' << original_side << ',' << box << ',' << run.plans << ','
                << trial.pose.size() << ',' << side(trial.pose) << ',' << trial.order << ',' << trial.first_shift << ','
                << trial.second_shift << ',' << trial.first_priority << ',' << trial.second_priority << ','
                << trial.first_transverse << '\n';
            ++donors;
            plans += run.plans;
            if (best.size() == 8 && rank(trial) >= rank(best.back())) continue;
            if (!feasible(trial.pose) || side(trial.pose) > box) throw std::logic_error("Infeasible seam result");
            best.push_back(trial);
            std::sort(best.begin(),best.end(),[](const auto& a,const auto& b) { return rank(a)<rank(b); });
            if (best.size() > 8) best.pop_back();
        }
        for (auto& trial : best) {
            if (int(trial.pose.size()) > n) trial.pose.resize(n);
            const std::string tag = "from_"+std::to_string(trial.donor)+"_box_"+
                                    std::to_string(int(std::round(margin*1000)));
            write(seeds,trial,n,tag);
        }
        seeds.flush();
        out.flush();
        std::cout << "n=" << n << " box=" << std::setprecision(14) << box << " donors=" << donors
                  << " plans=" << plans << " best=" << (best.empty() ? 0 : best.front().pose.size()) << std::endl;
    }
}
