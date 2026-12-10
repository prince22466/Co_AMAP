// Place a rigid donor patch and test whether it can replace fewer host squares.
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string_view>
#include <tuple>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double wall_gap=1e-8;
constexpr int cell_count=25;
constexpr double cell_pitch=1.5;

struct Entry { std::string label; Layout pose; };

std::vector<Entry> read(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read "+path);
    std::vector<Entry> result;
    int number,source,count;
    std::string label;
    while (file>>number>>source>>label>>count) {
        Entry entry{label,{}};
        for (int i=0;i<count;++i) {
            double x,y,angle;
            if (!(file>>x>>y>>angle)) throw std::runtime_error("Incomplete donor "+label);
            entry.pose.push_back(tile(x,y,angle));
        }
        if (entry.pose.empty()) throw std::runtime_error("Empty donor "+label);
        result.push_back(std::move(entry));
    }
    if (result.empty()) throw std::runtime_error("No donors in "+path);
    return result;
}

double penetration(const Tile& a,const Tile& b) {
    const double dx=b.x-a.x,dy=b.y-a.y;
    const double limit=a.half+b.half+guard;
    if (std::abs(dx)>=limit || std::abs(dy)>=limit) return -1.;
    const double c=a.c*b.c+a.s*b.s,s=a.c*b.s-a.s*b.c;
    const double support=(1.+std::abs(c)+std::abs(s))*.5;
    const double separated=std::max({std::abs(a.c*dx+a.s*dy),std::abs(-a.s*dx+a.c*dy),
                                      std::abs(b.c*dx+b.s*dy),std::abs(-b.s*dx+b.c*dy)});
    return support-separated+guard;
}

struct ConflictList {
    std::array<int,16> ids{};
    std::array<double,16> depth{};
    int count=0;
};

struct Host {
    Entry entry;
    Layout anchors;
    std::array<std::vector<int>,cell_count*cell_count> cells;

    explicit Host(Entry original,Layout where) : entry(std::move(original)),anchors(std::move(where)) {
        for (int i=0;i<int(entry.pose.size());++i) {
            const auto& t=entry.pose[i];
            cells[cell(t.y)*cell_count+cell(t.x)].push_back(i);
        }
    }

    static int cell(double x) { return std::clamp(int(std::floor(x/cell_pitch)),0,cell_count-1); }

    const Tile* nearest(double x,double y,double angle) const {
        const Tile* best=nullptr;
        double limit=.43*.43;
        for (int r=cell(y-.43);r<=cell(y+.43);++r) for (int c=cell(x-.43);c<=cell(x+.43);++c) {
            for (int i : cells[r*cell_count+c]) {
                const auto& t=entry.pose[i];
                if (std::abs(std::remainder(t.angle-angle,pi/2))>.22) continue;
                const double dx=t.x-x,dy=t.y-y;
                const double dist=dx*dx+dy*dy;
                if (dist<limit) { best=&t; limit=dist; }
            }
        }
        return best;
    }

    ConflictList blockers(const Tile& t) const {
        ConflictList list;
        for (int y=cell(t.y-distance_limit);y<=cell(t.y+distance_limit);++y) {
            for (int x=cell(t.x-distance_limit);x<=cell(t.x+distance_limit);++x) {
                for (int j : cells[y*cell_count+x]) {
                    const double v=penetration(t,entry.pose[j]);
                    if (v<=0.) continue;
                    if (list.count==int(list.ids.size())) throw std::logic_error("Too many local blockers");
                    list.ids[list.count]=j;
                    list.depth[list.count++]=v;
                }
            }
        }
        return list;
    }
};

struct Patch {
    std::string donor;
    int anchor;
    double radius;
    std::array<Layout,8> alternatives;
};

std::vector<Patch> patches(const std::vector<Entry>& donors,int stride) {
    std::vector<Patch> result;
    for (const auto& source : donors) {
        for (int i=0;i<int(source.pose.size());i+=stride) {
            const auto& anchor=source.pose[i];
            for (double radius : {1.65,2.43,3.37,4.48}) {
                if (radius>2.5 && i%(2*stride)) continue;
                Patch piece{source.label,i,radius,{}};
                for (const auto& q : source.pose) {
                    const double x=q.x-anchor.x,y=q.y-anchor.y;
                    if (std::hypot(x,y)>radius) continue;
                    for (int sym=0;sym<8;++sym) {
                        const int sx=sym&1 ? -1 : 1, sy=sym&2 ? -1 : 1;
                        if (sym&4) piece.alternatives[sym].push_back(tile(sy*y,sx*x,-sx*sy*q.angle));
                        else piece.alternatives[sym].push_back(tile(sx*x,sy*y,sx*sy*q.angle));
                    }
                }
                if (piece.alternatives[0].size()>=4) result.push_back(std::move(piece));
            }
        }
    }
    return result;
}

std::vector<Patch> perimeter_patches(const std::vector<Entry>& donors) {
    std::vector<Patch> result;
    constexpr std::array<std::pair<double,double>,8> depths{{
        {1.19,1.19},{1.19,2.54},{2.54,1.19},{2.54,2.54},
        {1.22,3.69},{3.69,1.22},{3.69,3.69},{5.08,5.08}
    }};
    constexpr std::array<std::pair<double,double>,6> reaches{{
        {1.,1.},{1.,.51},{.51,1.},{.34,.34},{.62,.62},{.83,.83}
    }};
    for (const auto& source : donors) for (int corner=0;corner<4;++corner) {
        const int sx=corner&1 ? -1 : 1, sy=corner&2 ? -1 : 1;
        double low_x=1e10,low_y=1e10,high_x=-1e10,high_y=-1e10;
        for (const auto& t : source.pose) {
            low_x=std::min(low_x,sx*t.x-t.half);
            low_y=std::min(low_y,sy*t.y-t.half);
            high_x=std::max(high_x,sx*t.x+t.half);
            high_y=std::max(high_y,sy*t.y+t.half);
        }
        for (int d=0;d<int(depths.size());++d) for (int l=0;l<int(reaches.size());++l) {
            const auto [low_side,left_side]=depths[d];
            const auto [horizontal,vertical]=reaches[l];
            const double length=(high_x-low_x)*horizontal,height=(high_y-low_y)*vertical;
            Patch piece{source.label+"_"+std::to_string(corner)+"_"+std::to_string(d)+"_"+std::to_string(l),
                        corner,low_side,{}};
            for (const auto& t : source.pose) {
                const double x=sx*t.x-low_x,y=sy*t.y-low_y;
                if (!((y<=low_side && x<=length) || (x<=left_side && y<=height))) continue;
                for (int sym=0;sym<8;++sym) {
                    const int u=sym&1 ? -1 : 1,v=sym&2 ? -1 : 1;
                    if (sym&4) piece.alternatives[sym].push_back(tile(v*y,u*x,-sx*sy*u*v*t.angle));
                    else piece.alternatives[sym].push_back(tile(u*x,v*y,sx*sy*u*v*t.angle));
                }
            }
            if (piece.alternatives[0].size()>=4) result.push_back(std::move(piece));
        }
    }
    return result;
}

std::pair<int,Layout> union_at(const Host& host,const Layout& graft,const std::vector<ConflictList>& conflicts,
                               double allowance,bool construct) {
    // Restrict the graph to host squares touched by the graft.
    std::array<int,max_n> mapping;
    mapping.fill(-1);
    Layout neighbors;
    std::vector<Edges> graph(graft.size());
    for (int i=0;i<int(graft.size());++i) {
        const auto& blockers=conflicts[i];
        for (int k=0;k<blockers.count;++k) {
            if (blockers.depth[k]<=allowance) continue;
            const int j=blockers.ids[k];
            if (mapping[j]<0) {
                mapping[j]=int(neighbors.size());
                neighbors.push_back(host.entry.pose[j]);
            }
            graph[i].indexes[graph[i].count++]=mapping[j];
        }
    }
    Matching match(graph,int(neighbors.size()));
    const int gain=int(graft.size())-match.solve(int(graft.size()));
    if (!construct || gain<=0) return {gain,{}};
    auto kept=match.independent_set(graft,neighbors);
    for (int j=0;j<int(host.entry.pose.size());++j) if (mapping[j]<0) kept.push_back(host.entry.pose[j]);
    if (kept.size()!=host.entry.pose.size()+gain) throw std::logic_error("Graft cardinality mismatch");
    return {gain,std::move(kept)};
}

struct Offer {
    std::string host,donor;
    int serial,anchor,sym,gain,patch_size;
    double radius,x,y,turn,soft;
    Layout pose;
    Layout patch;
};

struct Search {
    std::size_t placed=0, graphs=0, soft=0, strict=0;
    std::vector<Offer> leaders;
};

void register_patch(const Host& host,const Layout& graft,double& x,double& y,double& angle) {
    for (int step=0;step<2;++step) {
        const double c=std::cos(angle),s=std::sin(angle);
        double px=0.,py=0.,qx=0.,qy=0.,dot=0.,cross=0.;
        int used=0;
        for (const auto& t : graft) {
            const auto* match=host.nearest(x+c*t.x-s*t.y,y+s*t.x+c*t.y,t.angle+angle);
            if (!match) continue;
            px+=t.x;
            py+=t.y;
            qx+=match->x;
            qy+=match->y;
            dot+=t.x*match->x+t.y*match->y;
            cross+=t.x*match->y-t.y*match->x;
            ++used;
        }
        if (used<3) return;
        dot-=(px*qx+py*qy)/used;
        cross-=(px*qy-py*qx)/used;
        const double turn=std::clamp(std::atan2(cross,dot)-angle,-.038,.038);
        angle+=turn;
        const double u=std::cos(angle),v=std::sin(angle);
        x+=std::clamp((qx-u*px+v*py)/used-x,-.11,.11);
        y+=std::clamp((qy-v*px-u*py)/used-y,-.11,.11);
    }
}

Layout position(const Layout& core,double x,double y,double turn,double box) {
    Layout result;
    if (std::abs(turn)<1e-10) {
        for (auto t : core) {
            t.x+=x;
            t.y+=y;
            if (std::min(t.x,t.y)>t.half+wall_gap && std::max(t.x,t.y)+t.half<box-wall_gap) result.push_back(t);
        }
    } else {
        const double c=std::cos(turn),s=std::sin(turn);
        for (const auto& t : core) {
            const Tile rotated=tile(x+c*t.x-s*t.y,y+s*t.x+c*t.y,t.angle+turn);
            if (std::min(rotated.x,rotated.y)>rotated.half+wall_gap &&
                std::max(rotated.x,rotated.y)+rotated.half<box-wall_gap) result.push_back(rotated);
        }
    }
    return result;
}

double try_graft(Search& search,const Host& host,const Patch& patch,int serial,int sym,double x,double y,
                 double turn,double box,double ceiling) {
    const auto graft=position(patch.alternatives[sym],x,y,turn,box);
    if (graft.size()<3) return 1.;
    ++search.placed;
    std::vector<ConflictList> conflicts;
    for (const auto& t : graft) conflicts.push_back(host.blockers(t));
    double hi=ceiling;
    const auto matches = [&](double limit,bool construct=false) {
        ++search.graphs;
        return union_at(host,graft,conflicts,limit,construct);
    };
    if (matches(hi).first<=0) return 1.;
    ++search.soft;
    double lo=0.;
    if (matches(0.).first>0) {
        hi=0.;
        ++search.strict;
    } else {
        for (int t=0;t<16;++t) {
            const double mid=(lo+hi)*.5;
            if (matches(mid).first>0) hi=mid;
            else lo=mid;
        }
    }
    constexpr int keep=14;
    if (int(search.leaders.size())>=keep && hi>search.leaders.back().soft) return hi;
    const auto same=std::find_if(search.leaders.begin(),search.leaders.end(),[&](const Offer& o) {
        return o.host==host.entry.label && o.donor==patch.donor && std::hypot(x-o.x,y-o.y)<2.05;
    });
    if (same!=search.leaders.end() && hi>=same->soft) return hi;
    auto [gain,pose]=matches(hi,true);
    if (pose.empty()) throw std::logic_error("The retained graft did not increase count");
    if (same!=search.leaders.end()) search.leaders.erase(same);
    search.leaders.push_back({host.entry.label,patch.donor,serial,patch.anchor,sym,gain,int(graft.size()),
                              patch.radius,x,y,turn,hi,std::move(pose),graft});
    std::stable_sort(search.leaders.begin(),search.leaders.end(),[](const auto& a,const auto& b) {
        return std::tie(a.soft,a.serial)<std::tie(b.soft,b.serial);
    });
    if (int(search.leaders.size())>keep) search.leaders.pop_back();
    return hi;
}

void polish(Search& search,const std::vector<Host>& hosts,const std::vector<Patch>& pool,
            double box,const std::string& path) {
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file,line)) throw std::runtime_error("Cannot read graft offers");
    int evaluations=0;
    while (std::getline(file,line)) {
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        int n,trial,anchor,sym,tiles,gain;
        double radius,x,y,turn,before;
        std::string host,donor;
        if (!(row>>n>>host>>donor>>trial>>anchor>>sym>>radius>>tiles>>x>>y>>turn>>before>>gain)) {
            throw std::runtime_error("Invalid graft offer");
        }
        const auto shape=std::find_if(pool.begin(),pool.end(),[&](const Patch& patch) {
            return patch.donor==donor && patch.anchor==anchor && std::abs(patch.radius-radius)<1e-10;
        });
        const auto frame=std::find_if(hosts.begin(),hosts.end(),[&](const Host& candidate) {
            return candidate.entry.label==host;
        });
        if (shape==pool.end() || frame==hosts.end() || sym<0 || sym>=8) throw std::runtime_error("Unknown graft offer");
        double best=try_graft(search,*frame,*shape,evaluations++,sym,x,y,turn,box,before+1e-6);
        if (best>=1.) throw std::logic_error("Recorded graft could not be reconstructed");
        for (double step : {.072,.035,.017,.007,.0028,.0011,.00038}) {
            const double initial_x=x,initial_y=y,initial_turn=turn;
            for (int i=-1;i<=1;++i) for (int j=-1;j<=1;++j) for (int k=-1;k<=1;++k) {
                if (!i && !j && !k) continue;
                const double px=initial_x+i*step,py=initial_y+j*step,angle=initial_turn+.34*k*step;
                const double score=try_graft(search,*frame,*shape,evaluations++,sym,px,py,angle,box,best+1e-6);
                if (score<best) { best=score; x=px; y=py; turn=angle; }
            }
            if (best==0.) break;
        }
    }
}

void check() {
    const Host one({"one",{tile(1.0001,.61,0.)}},{tile(1.,.61,0.)});
    const Layout graft{tile(.50001,.61,0.),tile(1.50002,.61,0.)};
    std::vector<ConflictList> hits;
    for (const auto& t : graft) hits.push_back(one.blockers(t));
    const auto [gain,packed]=union_at(one,graft,hits,0.,true);
    if (gain!=1 || packed.size()!=2 || conflict(packed[0],packed[1])) throw std::logic_error("Graft control failed");
    const Host row({"row",{tile(.5,.51,0.),tile(1.5,.51,0.)}},{tile(1.,.51,0.)});
    std::vector<ConflictList> crowded;
    for (const auto& t : graft) crowded.push_back(row.blockers(t));
    if (union_at(row,graft,crowded,0.,false).first) throw std::logic_error("Overfilled control failed");
    const Layout points{tile(0.,0.,0.),tile(1.05,0.,0.),tile(0.,1.05,0.),tile(1.05,1.05,0.)};
    const auto transformed=position(points,2.1,2.7,.04,5.);
    const Host fixture({"phase",transformed},{tile(2.,2.6,0.)});
    double x=2.,y=2.6,angle=0.;
    register_patch(fixture,points,x,y,angle);
    if (std::abs(x-2.1)>1e-10 || std::abs(y-2.7)>1e-10 || std::abs(angle-.04)>1e-10) {
        throw std::logic_error("Rigid phase registration control failed");
    }
    Layout grid;
    for (int j=0;j<4;++j) for (int i=0;i<4;++i) {
        grid.push_back(tile(.5+i*1.00001,.5+j*1.00001,0.));
    }
    const auto corners=perimeter_patches({{"grid",grid}});
    if (corners.front().alternatives.front().size()!=7) throw std::logic_error("Perimeter extraction failed");
    const auto opposite=position(corners.front().alternatives[7],4.0002,4.0002,0.,4.0003);
    if (opposite.size()!=7) throw std::logic_error("Perimeter docking failed");
    for (std::size_t j=0;j<opposite.size();++j) for (std::size_t i=0;i<j;++i) {
        if (conflict(opposite[i],opposite[j])) throw std::logic_error("A reflected perimeter overlaps");
    }
    std::cout << "Local graph gain, overfilled, rigid registration and perimeter controls passed\n";
}

void run(int n,double box,int samples,double slack,int seed,const std::string& hosts_path,
         const std::string& anchors_path,const std::string& donors_path,const std::string& output,
         const std::string& report,bool align,const std::string& polish_path,bool perimeter) {
    auto bases=read(hosts_path);
    auto points=read(anchors_path);
    if (bases.size()!=points.size()) throw std::runtime_error("A host is missing its anchor samples");
    std::vector<Host> hosts;
    for (int b=0;b<int(bases.size());++b) {
        if (bases[b].label!=points[b].label || int(bases[b].pose.size())!=n-1) {
            throw std::runtime_error("Invalid host/anchor pairing");
        }
        hosts.emplace_back(std::move(bases[b]),std::move(points[b].pose));
    }
    const auto sources=read(donors_path);
    const std::vector<Patch> pool=perimeter ? perimeter_patches(sources) : patches(sources,5);
    if (pool.empty()) throw std::runtime_error("No usable patches");
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> centered(-1.,1.);
    Search search;
    if (!polish_path.empty()) polish(search,hosts,pool,box,polish_path);
    for (int serial=0;polish_path.empty() && serial<samples;++serial) {
        const auto& host=hosts[rng()%hosts.size()];
        const auto& patch=pool[rng()%pool.size()];
        const auto& anchor=host.anchors[rng()%host.anchors.size()];
        const int sym=rng()%8;
        if (perimeter) {
            const bool flip_x=sym&(sym&4 ? 2 : 1),flip_y=sym&(sym&4 ? 1 : 2);
            const double magnitude=std::array<double,7>{0.,.035,.10,.24,.53,1.05,2.2}[rng()%7];
            constexpr double pad=4e-8;
            const double x=(flip_x ? box-pad : pad)+centered(rng)*magnitude;
            const double y=(flip_y ? box-pad : pad)+centered(rng)*magnitude;
            const double turn=serial%5 ? 0. : centered(rng)*.020;
            try_graft(search,host,patch,serial,sym,x,y,turn,box,slack);
            if (search.strict>=4) break;
            continue;
        }
        const double magnitude=std::array<double,5>{0.,.04,.10,.22,.38}[rng()%5];
        double x=anchor.x+centered(rng)*magnitude,y=anchor.y+centered(rng)*magnitude;
        double turn=serial%3 ? 0. : centered(rng)*.065;
        if (align && serial%6) {
            const auto& shape=patch.alternatives[sym];
            const auto middle=std::find_if(shape.begin(),shape.end(),[](auto t) { return t.x==0. && t.y==0.; });
            if (middle!=shape.end()) {
                const double phase=std::remainder(anchor.angle-middle->angle,pi/2);
                if (std::abs(phase)<.33) turn=phase;
            }
            register_patch(host,shape,x,y,turn);
            if (serial%3) { x+=centered(rng)*.045; y+=centered(rng)*.045; }
        }
        try_graft(search,host,patch,serial,sym,x,y,turn,box,slack);
        if (search.strict>=4) break;
    }
    std::ofstream out(output),log(report);
    if (!out || !log) throw std::runtime_error("Cannot open graft output");
    std::ofstream pieces;
    if (perimeter) {
        pieces.open(output+".patches");
        if (!pieces) throw std::runtime_error("Cannot save perimeter patches");
        pieces << std::setprecision(17);
    }
    out << std::setprecision(17);
    log << "n,host,donor,trial,anchor,symmetry,radius,patch_count,x,y,turn,minimum_overlap,gain\n";
    log << std::setprecision(17);
    for (const auto& item : search.leaders) {
        out << n << ' ' << box << " graft_" << item.serial << ' ' << n << '\n';
        for (int i=0;i<n;++i) {
            const auto& t=item.pose[i];
            out << t.x << ' ' << t.y << ' ' << t.angle << '\n';
        }
        if (perimeter) {
            pieces << n << ' ' << box << " graft_" << item.serial << ' ' << item.patch.size() << '\n';
            for (const auto& t : item.patch) pieces << t.x << ' ' << t.y << ' ' << t.angle << '\n';
        }
        log << n << ',' << item.host << ',' << item.donor << ',' << item.serial << ',' << item.anchor << ',' << item.sym
            << ',' << item.radius << ',' << item.patch_size << ',' << item.x << ',' << item.y << ',' << item.turn
            << ',' << item.soft << ',' << item.gain << '\n';
    }
    std::cout << n << ' ' << pool.size() << " patches, " << search.placed << " placements, " << search.graphs
              << " matching models, " << search.soft << " soft gains, " << search.strict << " strict gains\n";
}
}

int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string_view(argv[1])=="--check") { check(); return 0; }
        const bool align=argc==12 && std::string_view(argv[11])=="--align";
        const bool polish=argc==13 && std::string_view(argv[11])=="--polish";
        const bool polish_perimeter=argc==13 && std::string_view(argv[11])=="--polish-perimeter";
        const bool perimeter=polish_perimeter || (argc==12 && std::string_view(argv[11])=="--perimeter");
        if (argc!=11 && !align && !polish && !perimeter) {
            std::cerr << "Usage: graft_augment n side samples slack seed hosts.txt anchors.txt donors.txt output.txt offers.csv [--align|--polish prior.csv|--perimeter|--polish-perimeter prior.csv]\n";
            return 2;
        }
        const int n=std::stoi(argv[1]),samples=std::stoi(argv[3]);
        const double side=std::stod(argv[2]),slack=std::stod(argv[4]);
        if (n<2 || n>max_n || side<=2. || side>=33. || samples<=0 || slack<=0.) {
            throw std::invalid_argument("Invalid graft budget");
        }
        run(n,side,samples,slack,std::stoi(argv[5]),argv[6],argv[7],argv[8],argv[9],argv[10],align,
            polish || polish_perimeter ? argv[12] : "",perimeter);
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
