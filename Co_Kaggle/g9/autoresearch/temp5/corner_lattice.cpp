// Construct layouts from a tilted lattice and independently aligned corners.
#include <iomanip>
#include <iostream>
#include <string_view>
#include <tuple>

#include "corner_geometry.hpp"

namespace {
using namespace packing;
using namespace corner_packing;

struct Result {
    int total = 0, tilted = 0, partition = 0;
    double angle = 0., x = 0., y = 0., box = 0.;
    Layout layout;
};

auto quality(const Result& result,int desired) {
    const int surplus = std::max(0,result.total-desired);
    const int keep_tilt = std::max(0,result.tilted-surplus);
    return std::tuple(-std::min(result.total,desired),surplus || result.total==desired ? keep_tilt : 0,
                      side(result.layout));
}

Layout prefer_upright(const Layout& upright,const Layout& tilted,const std::vector<Edges>& graph) {
    std::vector<Edges> reverse(tilted.size());
    for (int i=0;i<int(graph.size());++i) {
        for (int k=0;k<graph[i].count;++k) {
            auto& target = reverse[graph[i].indexes[k]];
            if (target.count==int(target.indexes.size())) throw std::logic_error("Too many reverse conflicts");
            target.indexes[target.count++] = i;
        }
    }
    Matching match(reverse,int(upright.size()));
    match.solve(int(upright.size()+tilted.size()+1));
    auto result = match.independent_set(tilted,upright);
    std::stable_partition(result.begin(),result.end(),[](auto square) { return square.angle==0.; });
    return result;
}

Result screen(const Corners& axes,double box,double slack,double angle,double step_x,double step_y,
              double spacing = pitch,int desired = 0) {
    const Lattice tilted(box,angle,step_x,step_y,spacing);
    std::vector<Edges> all_links;
    all_links.reserve(axes.pool.size());
    for (const auto& cell : axes.pool) all_links.push_back(tilted.conflicts(cell,slack));
    Result best;
    for (int config=0;config<int(axes.partitions.size());++config) {
        const auto& selected = axes.partitions[config];
        std::vector<Edges> graph;
        graph.reserve(selected.size());
        for (int index : selected) graph.push_back(all_links[index]);
        const int possible = int(selected.size()+tilted.tiles.size());
        const int stop = desired ? possible-std::min(best.total,desired)+1 : possible-best.total;
        if (stop<=0) continue;
        Matching matching(graph,int(tilted.tiles.size()));
        const int used = matching.solve(stop);
        if (used>=stop) continue;
        Layout upright;
        upright.reserve(selected.size());
        for (int index : selected) upright.push_back(axes.pool[index]);
        Layout packing = desired && possible-used>=desired ? prefer_upright(upright,tilted.tiles,graph) :
                                                              matching.independent_set(upright,tilted.tiles);
        if (int(packing.size())!=possible-used) throw std::logic_error("Corner union has the wrong count");
        const int rotated = int(std::count_if(packing.begin(),packing.end(),[](auto t) { return t.angle!=0.; }));
        Result candidate{possible-used,rotated,config,angle,step_x,step_y,box,std::move(packing)};
        if (!desired || quality(candidate,desired)<quality(best,desired)) best = std::move(candidate);
    }
    return best;
}

void check() {
    const Corners box(4.01);
    const auto t = screen(box,4.01,0.,.39,.25,.5);
    if (t.total!=16 || !legal(t.layout,4.01)) throw std::logic_error("Corner layout control failed");
    const Lattice lattice(6.,.41,.4,.2);
    for (const auto& p : Corners(6.).pool) {
        int matches = 0;
        for (const auto& q : lattice.tiles) matches += int(conflict(p,q));
        if (lattice.conflicts(p,0.).count!=matches) throw std::logic_error("Lattice lookup is incomplete");
    }
    const auto stairs = screen(Corners(6.07,true),6.07,0.,.39,.25,.5);
    if (stairs.total!=36 || !legal(stairs.layout,6.07)) throw std::logic_error("Corner staircase control failed");
    const auto upright = screen(Corners(6.07,true),6.07,0.,.39,.25,.5,pitch,36);
    if (upright.total!=36 || upright.tilted || !legal(upright.layout,6.07)) {
        throw std::logic_error("Upright preference control failed");
    }
    std::cout << "Corner and tilted-lattice controls passed\n";
}

void write(std::ostream& out,const Result& row,int n,const std::string& tag) {
    out << n << ' ' << row.box << ' ' << tag << ' ' << row.layout.size() << '\n';
    for (const auto& t : row.layout) out << t.x << ' ' << t.y << ' ' << t.angle << '\n';
}
} // namespace

int main(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--check") { check(); return 0; }
    if (argc!=6 && (argc!=7 || (std::string_view(argv[6])!="stair" && std::string_view(argv[6])!="upright"))) {
        std::cerr << "Usage: corner_lattice n published_side phases trials.csv layouts.txt [stair|upright]\n";
        return 2;
    }
    const int n = std::stoi(argv[1]), phases = std::stoi(argv[3]);
    const double published = std::stod(argv[2]);
    const bool stair = argc==7;
    const bool favor_upright = stair && std::string_view(argv[6])=="upright";
    if (n<1 || n>max_n || !(published>2.&&published<34.) || phases<1 || phases>18) {
        throw std::runtime_error("Invalid lattice search bounds");
    }
    std::ofstream out(argv[4]),seeds(argv[5]);
    if (!out || !seeds) throw std::runtime_error("Unable to create lattice logs");
    out << "n,box,slack,angle,phase_x,phase_y,partitions,count,tilted,partition,side,tilted_spacing\n" << std::setprecision(16);
    seeds << std::setprecision(16);
    std::vector<std::tuple<double,double,double>> conditions{{-5e-7,0.,pitch},{.010,0.,pitch},
                                                           {.025,.018,stair ? .992 : pitch}};
    if (stair) conditions.emplace_back(.055,.032,.984);
    if (favor_upright) conditions = {{.025,.018,.992},{.038,.023,.989}};
    for (auto [margin,slack,spacing] : conditions) {
        const double box = published+margin;
        const Corners corners(box,stair);
        std::vector<Result> retained;
        std::size_t trials = 0;
        for (int degrees=5;degrees<=45;degrees+=2) {
            const double angle = degrees*pi/180;
            Result leader;
            for (int x=0;x<phases;++x) for (int y=0;y<phases;++y) {
                auto result = screen(corners,box,slack,angle,double(x)/phases,double(y)/phases,spacing,
                                     favor_upright ? n : 0);
                if (result.layout.empty()) continue;
                const double length = side(result.layout);
                out << n << ',' << box << ',' << slack << ',' << angle << ',' << result.x << ',' << result.y << ','
                    << corners.partitions.size() << ',' << result.total << ',' << result.tilted << ','
                    << result.partition << ',' << length << ',' << spacing << '\n';
                ++trials;
                if (favor_upright ? quality(result,n)<quality(leader,n) :
                    result.total>leader.total || (result.total==leader.total && length<side(leader.layout))) {
                    leader = std::move(result);
                }
            }
            if (leader.total) retained.push_back(std::move(leader));
        }
        std::sort(retained.begin(),retained.end(),[favor_upright,n](const auto& a,const auto& b) {
            return favor_upright ? quality(a,n)<quality(b,n) :
                std::tuple(-a.total,side(a.layout))<std::tuple(-b.total,side(b.layout));
        });
        const std::string prefix = "lattice_"+std::to_string(int(std::round(margin*1000)))+"_";
        for (int k=0;k<int(std::min(std::size_t(7),retained.size()));++k) {
            auto& candidate = retained[k];
            if (!slack && !legal(candidate.layout,box)) throw std::logic_error("A strict lattice output overlaps");
            if (int(candidate.layout.size())>n) candidate.layout.resize(n);
            write(seeds,candidate,n,prefix+std::to_string(k));
        }
        out.flush();
        seeds.flush();
        std::cout << "n=" << n << " box=" << std::setprecision(15) << box << " slack=" << slack
                  << " plans=" << trials*corners.partitions.size() << " best=" << retained.front().total << std::endl;
    }
}
