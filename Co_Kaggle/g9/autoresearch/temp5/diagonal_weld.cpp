// Join diagonally shifted donor layouts with exact bipartite selection.
#include <iomanip>
#include <iostream>
#include <map>
#include <string_view>
#include <tuple>

#include "corner_geometry.hpp"

namespace {
using namespace corner_packing;
constexpr double room = 3e-8;
constexpr int cell_side = 34;

Layout orient(const Layout& pose, int sym) {
    Layout result;
    for (auto t : pose) {
        if (sym & 1) { std::swap(t.x,t.y); t.angle = -t.angle; }
        if (sym & 2) { t.x = -t.x; t.angle = -t.angle; }
        if (sym & 4) { t.y = -t.y; t.angle = -t.angle; }
        result.push_back(tile(t.x,t.y,t.angle));
    }
    const auto box = bounds(result);
    for (auto& t : result) {
        t.x = (t.x-box[0])*pitch;
        t.y = (t.y-box[1])*pitch;
    }
    const auto aligned = bounds(result);
    for (auto& t : result) { t.x -= aligned[0]; t.y -= aligned[1]; }
    return result;
}

struct Grid {
    std::array<std::vector<int>, cell_side*cell_side> cells;

    explicit Grid(const Layout& pose) {
        for (int i=0; i<int(pose.size()); ++i) {
            const auto& t = pose[i];
            if (t.x<0 || t.y<0 || t.x>=cell_side || t.y>=cell_side) {
                throw std::logic_error("Donor lies outside the weld index");
            }
            cells[int(t.y)*cell_side+int(t.x)].push_back(i);
        }
    }

    Edges edges(Tile target, const Layout& other, double dx, double dy, double slack) const {
        Edges links;
        target.x -= dx;
        target.y -= dy;
        const auto first = [](double x) { return std::max(0,int(std::floor(x-distance_limit))); };
        const auto last = [](double x) { return std::min(cell_side-1,int(std::floor(x+distance_limit))); };
        for (int y=first(target.y), end_y=last(target.y);y<=end_y;++y) {
            for (int x=first(target.x), end_x=last(target.x);x<=end_x;++x) {
                for (auto j : cells[y*cell_side+x]) {
                    if (!cross_conflict(target,other[j],slack)) continue;
                    if (links.count==int(links.indexes.size())) throw std::logic_error("Weld index overflow");
                    links.indexes[links.count++] = j;
                }
            }
        }
        return links;
    }
};

struct Region {
    double x,y,w,h;

    int rows() const { return std::max(0,int(std::floor((h-room)/pitch))); }
    int cols() const { return std::max(0,int(std::floor((w-room)/pitch))); }
    int capacity() const { return rows()*cols(); }

    void fill(Layout& result) const {
        for (int j=0;j<rows();++j) for (int i=0;i<cols();++i) {
            result.push_back(tile(x+.5+room*.5+pitch*i,y+.5+room*.5+pitch*j,0.));
        }
    }
};

struct Recipe {
    int n = 0, m = 0, k = 0, a = 0, b = 0, count = 0;
    double dx = 0., dy = 0., length = 0.;
    Layout pose;
    double turn_a = 0., turn_b = 0.;
};

struct Trial {
    int n;
    double cap, slack;
    std::size_t graphs = 0, pair_edges = 0;
    std::vector<Recipe> best;

    int retained_count() const { return best.empty() ? 0 : best.front().count; }

    void attempt(int m, int k, int ps, int qs, const Layout& p, const Layout& q, const Grid& index,
                 double dx, double dy, const Borders& a, const Borders& b, int extension,
                 double turn_a = 0., double turn_b = 0.) {
        const double w = std::max(a[2],b[2]+dx), h = std::max(a[3],b[3]+dy);
        if (w>cap || h>cap) return;
        const double length = std::max(w,h);
        const Region lower{a[2],0.,w-a[2],std::min(dy,a[3])};
        const Region upper{0.,a[3],dx,h-a[3]};
        const Region top{0.,h,extension ? w : cap,cap-h};
        const Region right{w,0.,cap-w,extension ? cap : h};
        const int extras = lower.capacity()+upper.capacity()+top.capacity()+right.capacity();
        const int total = int(p.size()+q.size())+extras;
        const int cutoff = std::min(n,retained_count())-2;
        if (total<cutoff) return;
        std::vector<Edges> graph;
        graph.reserve(p.size());
        for (auto t : p) {
            graph.push_back(index.edges(t,q,dx,dy,slack));
            pair_edges += graph.back().count;
        }
        ++graphs;
        Matching solution(graph,int(q.size()));
        const int removed = solution.solve(total-cutoff+1);
        const int count = total-removed;
        if (count<cutoff) return;
        auto identity = [=](const Recipe& r) {
            return r.m==m && r.k==k && r.a==ps && r.b==qs &&
                   r.turn_a==turn_a && r.turn_b==turn_b;
        };
        const auto existing = std::find_if(best.begin(),best.end(),identity);
        const auto cost = [this](const Recipe& r) { return std::tuple(-std::min(n,r.count),r.length); };
        const double envelope = std::max(top.capacity() || right.capacity() ? cap : length,length);
        Recipe candidate{n,m,k,ps,qs,count,0.,0.,0.,{}};
        candidate.dx = dx;
        candidate.dy = dy;
        candidate.length = envelope;
        candidate.turn_a = turn_a;
        candidate.turn_b = turn_b;
        if (existing!=best.end() && cost(*existing)<=cost(candidate)) return;
        constexpr std::size_t keep = 18;
        if (best.size()==keep && cost(best.back())<=cost(candidate)) return;

        Layout shifted = q;
        for (auto& t : shifted) { t.x += dx; t.y += dy; }
        Layout selected = solution.independent_set(p,shifted);
        lower.fill(selected);
        upper.fill(selected);
        top.fill(selected);
        right.fill(selected);
        if (int(selected.size())!=count) throw std::logic_error("Mismatch in weld cardinality");
        candidate.length = side(selected);
        candidate.pose = std::move(selected);
        if (existing!=best.end()) best.erase(existing);
        best.push_back(std::move(candidate));
        std::stable_sort(best.begin(),best.end(),[&](const Recipe& x,const Recipe& y) { return cost(x)<cost(y); });
        if (best.size()>keep) best.pop_back();
    }
};

Layout turn_donor(Layout pose, double turn) {
    if (turn==0.) return pose;
    const double radians = turn*pi/180., c = std::cos(radians), s = std::sin(radians);
    for (auto& t : pose) t = tile(c*t.x-s*t.y,s*t.x+c*t.y,t.angle+radians);
    const auto box = bounds(pose);
    for (auto& t : pose) { t.x -= box[0]; t.y -= box[1]; }
    return pose;
}

void save(const Trial& trial, const std::string& out, bool rotated = false) {
    std::ofstream seeds(out);
    if (!seeds) throw std::runtime_error("Cannot create weld seed file");
    seeds << std::setprecision(17);
    for (int i=0;i<int(trial.best.size());++i) {
        const auto& r = trial.best[i];
        seeds << trial.n << ' ' << r.m << ' ' << "weld" << '_' << i << '_' << r.m << '_' << r.k
              << '_' << r.a << '_' << r.b << ' ' << r.count << '\n';
        for (const auto& t : r.pose) seeds << t.x << ' ' << t.y << ' ' << t.angle << '\n';
        std::cout << trial.n << ',' << r.m << ',' << r.k << ',' << r.a << ',' << r.b << ',' << r.dx << ','
                  << r.dy << ',' << r.count << ',' << r.length;
        if (rotated) std::cout << ',' << r.turn_a << ',' << r.turn_b;
        std::cout << '\n';
    }
}

std::vector<double> nearby_shifts(double nominal, double maximum) {
    std::vector<double> result;
    for (double offset : {-.040,-.024,-.014,-.008,-.004,-.002,-.001,0.,.001,.002,.004,.008,.014,.024,.040}) {
        if (nominal+offset>=0. && nominal+offset<=maximum) result.push_back(nominal+offset);
    }
    if (std::abs(maximum-nominal)<.065) result.push_back(maximum);
    return result;
}

void run_rotated(const std::string& path, int n, double cap, double slack, const std::string& out,
                 int donor, int ps, int qs, double nominal_x, double nominal_y) {
    const auto poses = read_layouts(path);
    if (donor<1 || donor>max_n || poses[donor].empty()) throw std::runtime_error("Missing weld donor");
    const auto first = orient(poses[donor],ps), second = orient(poses[donor],qs);
    const std::vector<double> turns{0.,-.002,.002,-.005,.005,-.01,.01,-.02,.02,-.04,.04,
                                   -.06,.06,-.09,.09,-.13,.13,-.19,.19,-.27,.27};
    Trial trial{n,cap,slack,0,0,{}};
    for (double a_turn : turns) {
        const auto p = turn_donor(first,a_turn);
        const auto a = bounds(p);
        if (std::max(a[2],a[3])>cap) continue;
        for (double b_turn : turns) {
            const auto q = turn_donor(second,b_turn);
            const auto b = bounds(q);
            const Grid index(q);
            const auto dxs = nearby_shifts(nominal_x,cap-b[2]);
            const auto dys = nearby_shifts(nominal_y,cap-b[3]);
            for (double dx : dxs) for (double dy : dys) {
                trial.attempt(donor,donor,ps,qs,p,q,index,dx,dy,a,b,0,a_turn,b_turn);
            }
        }
    }
    save(trial,out,true);
    std::cerr << n << " angle_pairs=" << turns.size()*turns.size() << " graphs=" << trial.graphs
              << " edges=" << trial.pair_edges << " full_count=" << trial.retained_count() << '\n';
}

std::vector<double> shifts(double max, int steps, bool fine) {
    std::vector<double> result{0.};
    for (int k=1;k<=std::min(16,int(max));++k) {
        const double integer = k*pitch+2*room;
        if (max<integer) continue;
        const double width = std::min(.999,max-k-room);
        result.push_back(integer);
        for (int j=1;j<=steps;++j) result.push_back(k+width*j/(steps+1));
        if (fine) {
            for (double offset : {.0001,.0003,.001,.003,.006,.010,.018,.028,.045}) {
                if (offset<width) result.push_back(k+offset);
            }
        }
    }
    std::sort(result.begin(),result.end());
    result.erase(std::unique(result.begin(),result.end(),[](double a,double b) { return b-a<1e-8; }),result.end());
    return result;
}

void sweep(Trial& t, int m, int k, const Layout& first, const Layout& second, int steps, bool fine) {
    for (int ps : {0,2}) {
        const auto p = orient(first,ps);
        const auto a = bounds(p);
        for (int qs=0;qs<8;++qs) {
            const auto q = orient(second,qs);
            const auto b = bounds(q);
            const Grid index(q);
            const auto dxs = shifts(t.cap-b[2],steps,fine);
            const auto dys = shifts(t.cap-b[3],steps,fine);
            for (double dx : dxs) for (double dy : dys) {
                if (std::abs(std::floor(dx)-std::floor(dy))>2 && dx>0. && dy>0.) continue;
                if (dx==0. && dy==0.) continue;
                const double w = std::max(a[2],b[2]+dx), h = std::max(a[3],b[3]+dy);
                for (int extension : {0,1}) {
                    if (extension && (t.cap-w<1. || t.cap-h<1.)) continue;
                    t.attempt(m,k,ps,qs,p,q,index,dx,dy,a,b,extension);
                }
            }
        }
    }
}

void check() {
    Layout p;
    for (int i=0;i<6;++i) for (int j=0;j<6;++j) p.push_back(tile(.5+i,.5+j,0.));
    p = orient(p,0);
    const auto a = bounds(p);
    Trial trial{64,8.00001,0.,0,0,{}};
    trial.attempt(36,36,0,0,p,p,Grid(p),2.+1e-7,2.+1e-7,a,a,0);
    if (trial.retained_count()!=64 || !legal(trial.best.front().pose,trial.cap)) {
        throw std::runtime_error("Grid weld control failed");
    }
    const auto turned = turn_donor(p,.25);
    const auto box = bounds(turned);
    if (std::abs(box[0])+std::abs(box[1])>1e-12 || !legal(turned,side(turned))) {
        throw std::runtime_error("Rigid donor rotation control failed");
    }
    std::cout << "Grid weld, exact cross-pair selection and rigid rotation passed\n";
}

void run(const std::string& path, int n, double cap, double slack, const std::string& out,
         int limit, int steps, bool fine, int only, int mates) {
    const auto poses = read_layouts(path);
    std::vector<int> donors;
    std::map<int,std::vector<int>> by_size;
    std::array<double,max_n+1> lengths{};
    for (int m=1;m<=max_n;++m) {
        if (poses[m].empty() || (only && m!=only)) continue;
        const double length = side(poses[m]);
        const int k = int(std::floor(length+1e-8));
        if (length+1.>cap || k<9 || m<=k*k || k+16<int(cap)) continue;
        donors.push_back(m);
        lengths[m] = length;
        by_size[k].push_back(m);
    }
    const auto priority = [&](int m) {
        const int k = int(std::floor(lengths[m]+1e-8));
        const bool eligible = lengths[m]-k <= cap-std::floor(cap)-room;
        return std::tuple(!eligible,k*k-m,-k);
    };
    std::sort(donors.begin(),donors.end(),[&](int a,int b) { return priority(a)<priority(b); });
    if (int(donors.size())>limit) donors.resize(limit);
    Trial trial{n,cap,slack,0,0,{}};
    for (int m : donors) {
        sweep(trial,m,m,poses[m],poses[m],steps,fine);
        const int k = int(std::floor(lengths[m]+1e-8));
        int left = std::min(1,mates);
        for (auto it=by_size[k].rbegin();it!=by_size[k].rend() && left>0;++it) {
            if (*it==m || *it<m-3) continue;
            sweep(trial,m,*it,poses[m],poses[*it],steps,fine);
            --left;
        }
        if (mates>1) {
            int different = mates-1;
            for (int other : donors) {
                const int size = int(std::floor(lengths[other]+1e-8));
                if (size>=k || k-size>6 || lengths[other]-size > cap-std::floor(cap)+.003) continue;
                sweep(trial,m,other,poses[m],poses[other],steps,fine);
                if (--different==0) break;
            }
        }
    }
    if (n==367 && only==261 && !poses[261].empty()) {
        // Replay the translation in Penguin's published construction receipt.
        for (int a=0;a<8;++a) for (int b=0;b<8;++b) {
            const auto first = orient(poses[261],a), second = orient(poses[261],b);
            trial.attempt(261,261,a,b,first,second,Grid(second),3.00605970930011,3.0001063165842123,
                          bounds(first),bounds(second),0);
        }
    }
    save(trial,out);
    std::cerr << n << " donors=" << donors.size() << " graphs=" << trial.graphs << " edges=" << trial.pair_edges
              << " full_count=" << trial.retained_count() << '\n';
}
}

int main(int argc,char** argv) {
    try {
        std::cout << std::setprecision(14);
        if (argc==2 && std::string_view(argv[1])=="--check") { check(); return 0; }
        if (argc==12 && std::string_view(argv[1])=="--rotate") {
            run_rotated(argv[2],std::stoi(argv[3]),std::stod(argv[4]),std::stod(argv[5]),argv[6],
                        std::stoi(argv[7]),std::stoi(argv[8]),std::stoi(argv[9]),
                        std::stod(argv[10]),std::stod(argv[11]));
            return 0;
        }
        if (argc!=11) {
            std::cerr << "Usage: diagonal_weld donor.csv n cap slack seeds.txt limit phases fine only mates\n";
            std::cerr << "       diagonal_weld --rotate donor.csv n cap slack seeds.txt donor sym_a sym_b dx dy\n";
            return 2;
        }
        run(argv[1],std::stoi(argv[2]),std::stod(argv[3]),std::stod(argv[4]),argv[5],
            std::stoi(argv[6]),std::stoi(argv[7]),std::stoi(argv[8])!=0,std::stoi(argv[9]),std::stoi(argv[10]));
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
