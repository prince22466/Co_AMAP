// Compose two independently phased tilted grids with the surrounding upright grids.
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string_view>
#include <tuple>

#include "corner_geometry.hpp"

namespace {
using namespace corner_packing;

struct Region {
    double cosine, sine, middle, bend;

    double distance(const Tile& t,double box) const {
        const double x = t.x-box/2, y = t.y-box/2;
        return cosine*x+sine*y-middle*box + bend*std::abs(-sine*x+cosine*y);
    }
};

std::vector<Region> regions() {
    std::vector<Region> out;
    for (double angle : {0.,pi/4,-pi/4}) for (double offset : {-.19,0.,.19}) {
        out.push_back({std::cos(angle),std::sin(angle),offset,0.});
    }
    for (double bend : {-.50,.50}) {
        out.push_back({std::sqrt(.5),std::sqrt(.5),-.035,bend});
    }
    return out;
}

double fraction(int index,int base) {
    double result = 0., factor = 1.;
    while (index) {
        factor /= base;
        result += factor*(index%base);
        index /= base;
    }
    return result;
}

void link(Edges& edges,int index) {
    if (edges.count==int(edges.indexes.size())) throw std::logic_error("Too many cross-grid conflicts");
    edges.indexes[edges.count++] = index;
}

std::vector<std::vector<int>> join_tilts(const Lattice& a,const Lattice& b,
                                         const std::vector<Edges>& across,const Region& shape) {
    const int split = int(a.tiles.size());
    std::vector<int> first,second,remap(b.tiles.size(),-1);
    for (int i=0;i<split;++i) {
        if (shape.distance(a.tiles[i],a.box)<.69) first.push_back(i);
    }
    for (int j=0;j<int(b.tiles.size());++j) {
        if (shape.distance(b.tiles[j],b.box) <= -.69) continue;
        remap[j] = int(second.size());
        second.push_back(split+j);
    }
    std::vector<Edges> graph(first.size()),reverse(second.size());
    for (int i=0;i<int(first.size());++i) {
        const auto& edges = across[first[i]];
        for (int k=0;k<edges.count;++k) {
            const int j = remap[edges.indexes[k]];
            if (j<0) continue;
            link(graph[i],j);
            link(reverse[j],i);
        }
    }
    Matching match(graph,int(second.size())),backward(reverse,int(first.size()));
    const int limit = int(first.size()+second.size()+1);
    const int removed = match.solve(limit);
    if (backward.solve(limit)!=removed) throw std::logic_error("Tilts disagree on match cardinality");
    auto left = match.independent_set(first,second);
    auto right = backward.independent_set(second,first);
    std::sort(left.begin(),left.end());
    std::sort(right.begin(),right.end());
    if (left==right) return {std::move(left)};
    return {std::move(left),std::move(right)};
}

struct CutResult {
    int number = 0, tilted = 0, partition = 0, family = 0, phase = 0;
    double direction_a = 0., direction_b = 0.;
    Layout pose;
};

auto quality(const CutResult& result,int target) {
    const int extra = std::max(0,result.number-target);
    return std::tuple(-std::min(result.number,target),result.number>=target ? result.tilted-extra : 0,
                      side(result.pose));
}

CutResult refill(const Corners& corner,const Layout& inventory,const std::vector<Edges>& edges,
                 const std::vector<int>& mixed,int desired,int& plans) {
    CutResult best;
    std::vector<int> local(inventory.size(),-1);
    for (int i=0;i<int(mixed.size());++i) local[mixed[i]] = i;
    std::vector<Edges> cache(corner.pool.size());
    for (int i=0;i<int(edges.size());++i) {
        for (int k=0;k<edges[i].count;++k) {
            const int j = local[edges[i].indexes[k]];
            if (j>=0) link(cache[i],j);
        }
    }
    const bool favor_upright = desired>0;
    for (int c=0;c<int(corner.partitions.size());++c) {
        const auto& upright = corner.partitions[c];
        std::vector<Edges> graph;
        graph.reserve(upright.size());
        for (int id : upright) graph.push_back(cache[id]);
        const int candidates = int(upright.size()+mixed.size());
        const int stop = candidates-(favor_upright ? std::min(best.number,desired)-1 : best.number);
        if (stop<=0) continue;
        ++plans;
        Matching solve(graph,int(mixed.size()));
        const int removed = solve.solve(stop);
        if (removed>=stop) continue;
        const int total = candidates-removed;
        std::vector<int> combo;
        const int offset = int(inventory.size());
        std::vector<int> independent = upright;
        for (auto& index : independent) index += offset;
        if (favor_upright && total>=desired) {
            std::vector<Edges> reverse(mixed.size());
            for (int i=0;i<int(graph.size());++i) {
                for (int k=0;k<graph[i].count;++k) link(reverse[graph[i].indexes[k]],i);
            }
            Matching reverse_match(reverse,int(upright.size()));
            if (reverse_match.solve(candidates+1)!=removed) throw std::logic_error("Corner union miscount");
            combo = reverse_match.independent_set(mixed,independent);
        } else {
            combo = solve.independent_set(independent,mixed);
        }
        CutResult shot;
        shot.number = total;
        shot.partition = c;
        for (int id : combo) {
            if (id>=offset) shot.pose.push_back(corner.pool[id-offset]);
        }
        for (int id : combo) {
            if (id>=offset) continue;
            shot.pose.push_back(inventory[id]);
            ++shot.tilted;
        }
        if (quality(shot,favor_upright ? desired : 10001)<quality(best,favor_upright ? desired : 10001)) {
            best = std::move(shot);
        }
    }
    return best;
}

std::vector<Edges> corner_conflicts(const Corners& corner,const Lattice& a,const Lattice& b,double slack) {
    std::vector<Edges> result;
    result.reserve(corner.pool.size());
    for (const auto& cell : corner.pool) {
        auto neighbors = a.conflicts(cell,slack);
        const auto extra = b.conflicts(cell,slack);
        for (int k=0;k<extra.count;++k) link(neighbors,int(a.tiles.size())+extra.indexes[k]);
        result.push_back(neighbors);
    }
    return result;
}

void check() {
    const Lattice a(5.18,.34,.25,.5),b(5.18,-.43,.5,.75);
    const Region divider{.7071067811865475,.7071067811865475,0.,.2};
    std::vector<Edges> across;
    for (const auto& site : a.tiles) across.push_back(b.conflicts(site,0.));
    auto inventory = a.tiles;
    inventory.insert(inventory.end(),b.tiles.begin(),b.tiles.end());
    for (const auto& ids : join_tilts(a,b,across,divider)) {
        Layout pack;
        for (int id : ids) pack.push_back(inventory[id]);
        if (!legal(pack,5.18)) throw std::logic_error("Two-grid control overlaps");
        int plans = 0;
        const Corners corners(5.18);
        const auto edges = corner_conflicts(corners,a,b,0.);
        const auto result = refill(corners,inventory,edges,ids,25,plans);
        if (result.number!=25 || !legal(result.pose,5.18)) throw std::logic_error("Corner control fails");
    }
    std::cout << "Two-angle lattice and corner matching controls passed\n";
}

void write(std::ostream& out,const CutResult& row,int n,double box,const std::string& tag) {
    const int count = std::min(n,row.number);
    out << n << ' ' << box << ' ' << tag << ' ' << count << '\n';
    for (int i=0;i<count;++i) {
        const auto& t = row.pose[i];
        out << t.x << ' ' << t.y << ' ' << t.angle << '\n';
    }
}
} // namespace

int main(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--check") { check(); return 0; }
    if (argc!=6) {
        std::cerr << "Usage: two_lattices n target_side phase_samples trials.csv layouts.txt\n";
        return 2;
    }
    const int n = std::stoi(argv[1]),samples = std::stoi(argv[3]);
    const double target = std::stod(argv[2]);
    if (n<1 || n>max_n || !(target>2.&&target<34.) || samples<1 || samples>64) {
        throw std::runtime_error("Invalid two-lattice bounds");
    }
    std::ofstream out(argv[4]),seeds(argv[5]);
    if (!out || !seeds) throw std::runtime_error("Unable to create lattice logs");
    out << "n,box,slack,spacing,angle_a,angle_b,phase,region,tilted_unions,plans,count,tilted,partition,side\n"
        << std::setprecision(16);
    seeds << std::setprecision(16);
    const auto dividers = regions();
    for (auto [margin,slack,spacing] : {std::tuple{-5e-7,0.,pitch},std::tuple{.012,0.,pitch},
                                      std::tuple{.023,.014,.996},std::tuple{.040,.023,.992}}) {
        const double box = target+margin;
        const int desired = slack ? n : 10001;
        const Corners corners(box);
        std::vector<std::vector<CutResult>> saved(dividers.size());
        std::size_t trials = 0;
        int highest = 0;
        for (int left : {18,22,25,29,33,38,43,45}) {
            for (int right : {-40,-33,-29,-25,-22,-18,18,22,25,29,33,38,43,45}) {
                const double first = left*pi/180, second = right*pi/180;
                for (int phase=0;phase<samples;++phase) {
                    const Lattice a(box,first,fraction(phase,2),fraction(phase,3),spacing);
                    const Lattice b(box,second,fraction(phase+1,5),fraction(phase+1,7),spacing);
                    auto inventory = a.tiles;
                    inventory.insert(inventory.end(),b.tiles.begin(),b.tiles.end());
                    const auto edges = corner_conflicts(corners,a,b,slack);
                    std::vector<Edges> between;
                    between.reserve(a.tiles.size());
                    for (const auto& t : a.tiles) between.push_back(b.conflicts(t,slack));
                    for (int shape=0;shape<int(dividers.size());++shape) {
                        const auto unions = join_tilts(a,b,between,dividers[shape]);
                        CutResult best;
                        int plans = 0;
                        for (const auto& one : unions) {
                            auto test = refill(corners,inventory,edges,one,slack ? n : 0,plans);
                            if (quality(test,desired)<quality(best,desired)) best = std::move(test);
                        }
                        out << n << ',' << box << ',' << slack << ',' << spacing << ',' << first << ',' << second << ','
                            << phase << ',' << shape << ',' << unions.size() << ',' << plans << ',' << best.number << ','
                            << best.tilted << ',' << best.partition << ',' << side(best.pose) << '\n';
                        trials += plans;
                        highest = std::max(highest,best.number);
                        auto& good = saved[shape];
                        if (good.size()>=4 && quality(best,desired)>=quality(good.back(),desired)) continue;
                        best.direction_a = first;
                        best.direction_b = second;
                        best.family = shape;
                        best.phase = phase;
                        if (!slack && !legal(best.pose,box)) throw std::logic_error("A strict mixed layout overlaps");
                        good.push_back(std::move(best));
                        std::sort(good.begin(),good.end(),[desired](const auto& one,const auto& two) {
                            return quality(one,desired)<quality(two,desired);
                        });
                        if (good.size()>4) good.pop_back();
                    }
                }
            }
        }
        const std::string prefix = "two_"+std::to_string(int(std::round(margin*1000)))+"_";
        for (int shape=0;shape<int(saved.size());++shape) {
            for (int k=0;k<int(saved[shape].size());++k) {
                write(seeds,saved[shape][k],n,box,prefix+std::to_string(shape)+"_"+std::to_string(k));
            }
        }
        out.flush();
        seeds.flush();
        std::cout << "n=" << n << " box=" << std::setprecision(15) << box << " slack=" << slack
                  << " plans=" << trials << " best=" << highest << std::endl;
    }
}
