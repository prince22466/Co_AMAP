// Search filled-end L packings at fixed sides, extending the Ryu/Daniel/Fang/Karimi family.
#include <iomanip>
#include <iostream>
#include <string_view>
#include <tuple>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double eps = 2e-10;

struct Band {
    int columns = 0, rows = 0, side_columns = 0, end_count = 0, count = 0;
    double angle = 0., width = 0., length = 0., lift = 0., free = 0.;
    double fill_width = 0., shift_start = 0., shift_end = 0.;
};

int floor_count(double value) { return std::max(0,int(std::floor(value+eps))); }

void grid(Layout& result,double x,double y,int width,int height) {
    for (int j=0;j<height;++j) for (int i=0;i<width;++i) result.push_back(tile(x+i+.5,y+j+.5,0.));
}

std::vector<double> end_events(double width,double offset,double cosine,double sine,double free,int levels) {
    std::vector<double> steps;
    for (int k=1;k<=floor_count(width);++k) {
        const double start = 1.-(width-k-offset-sine)*sine/cosine;
        for (int level=0;level<levels && start+level<=free+eps;++level) {
            steps.push_back(std::max(0.,start+level));
        }
    }
    std::sort(steps.begin(),steps.end());
    return steps;
}

Band measure(int columns,double angle,double capacity,double length,bool* attempted = nullptr,
             double first=0.,double last=0.,bool shear=false) {
    const double c = std::cos(angle), s = std::sin(angle);
    const double width = columns*c+s, height = columns*s+c;
    if (width>capacity+eps || height>length+eps) return {};
    if (attempted) *attempted=true;
    const double spare = std::max(0.,capacity-width);
    const double shift_start = spare*first, shift_end = spare*last;
    const int rows = floor_count((length-height)*c-(shift_end-shift_start)*s)+1;
    if (rows==1 && first!=last) return {};
    if (rows>1 && rows-1+(shift_end-shift_start)*s<=0.) return {};
    const double free = std::max(0.,length-height-(rows-1)/c-(shift_end-shift_start)*s/c);
    const double fill_width = shear ? capacity : width;
    const int side_columns = shear ? 0 : floor_count(capacity-width);
    double lift = 0.;
    int fills = 0;
    if (s>1e-10) {
        const auto near_end = end_events(fill_width,shift_start,c,s,free,floor_count(length));
        const auto far_end = end_events(fill_width,fill_width-width-shift_end,c,s,free,floor_count(length));
        const auto count = [&](const std::vector<double>& events,double y) {
            return int(std::upper_bound(events.begin(),events.end(),y+3e-13)-events.begin());
        };
        fills = count(near_end,0.)+count(far_end,free);
        for (double y : near_end) {
            if (y>free) continue;
            const int ends = count(near_end,y)+count(far_end,free-y);
            if (ends>fills) { fills=ends; lift=y; }
        }
    }
    return {columns,rows,side_columns,fills,rows*columns+side_columns*floor_count(length)+fills,
            angle,width,length,lift,free,fill_width,shift_start,shift_end};
}

Layout build(const Band& band) {
    Layout result;
    const int width = band.columns;
    const double c = std::cos(band.angle), s = std::sin(band.angle);
    for (int j=0;j<band.rows;++j) for (int k=0;k<width;++k) {
        const double delta=(band.shift_end-band.shift_start)*j/std::max(1,band.rows-1);
        result.push_back(tile(band.shift_start+delta+s+(k+.5)*c-.5*s,
                              band.lift+j/c+delta*s/c+(k+.5)*s+.5*c,band.angle));
    }
    if (s>1e-10) {
        for (int mirrored : {0,1}) {
            const double lift = mirrored ? band.free-band.lift : band.lift;
            const double offset = mirrored ? band.fill_width-band.width-band.shift_end : band.shift_start;
            for (int level=0;level<floor_count(band.length) && level<=int(lift+band.fill_width*s/c+1);++level) {
                double allowed = std::max(0.,offset+s+(level+1.-lift)*c/s);
                const int cells = floor_count(band.fill_width-allowed);
                for (int i=0;i<cells;++i) {
                    const double x=band.fill_width-cells+i+.5, y=level+.5;
                    result.push_back(tile(mirrored ? band.fill_width-x : x,mirrored ? band.length-y : y,0.));
                }
            }
        }
    }
    grid(result,band.width,0.,band.side_columns,floor_count(band.length));
    if (int(result.size())!=band.count) throw std::logic_error("End-fill events disagreed with the generated sites");
    return result;
}

bool overlap(const Tile& t,const Tile& u) {
    const double dx=t.x-u.x,dy=t.y-u.y;
    if (std::max(std::abs(dx),std::abs(dy))>=t.half+u.half) return false;
    const double cosine=t.c*u.c+t.s*u.s,sine=t.s*u.c-t.c*u.s;
    const double needed=(1.+std::abs(cosine)+std::abs(sine))*.5;
    return std::max({std::abs(dx*t.c+dy*t.s),std::abs(-dx*t.s+dy*t.c),
                     std::abs(dx*u.c+dy*u.s),std::abs(-dx*u.s+dy*u.c)})<needed-1e-9;
}

bool feasible(const Layout& pose,double width,double height,bool verbose=false) {
    for (int i=0;i<int(pose.size());++i) {
        const auto& t=pose[i];
        if (t.x-t.half<-1e-9 || t.y-t.half<-1e-9 || t.x+t.half>width+1e-9 || t.y+t.half>height+1e-9) {
            if (verbose) std::cerr << "Outside " << i << ' ' << t.x << ' ' << t.y << ' ' << t.angle << '\n';
            return false;
        }
        for (int j=0;j<i;++j) {
            const auto& u=pose[j];
            if (overlap(t,u)) {
                if (verbose) std::cerr << "Overlap " << i << "/" << j << ' ' << t.x << ' ' << t.y << ' ' << t.angle
                                       << " and " << u.x << ' ' << u.y << ' ' << u.angle << '\n';
                return false;
            }
        }
    }
    return true;
}

Band optimum(double capacity,double length,int angular_steps,std::size_t& trials,bool shear=false) {
    Band best;
    if (capacity<1. || length<1.) return best;
    const auto offer = [&](int columns,double angle) {
        bool legal=false;
        const Band attempt=measure(columns,angle,capacity,length,&legal);
        trials+=legal;
        if (std::tie(attempt.count,attempt.end_count)>std::tie(best.count,best.end_count)) best=attempt;
        if (!shear || !legal || angle<1e-8 || capacity-attempt.width<1e-8) return;
        for (auto [first,last] : {std::pair{0.,0.},{1.,0.},{0.,1.},{1.,1.},{.5,.5},{.5,0.},{1.,.5}}) {
            const auto variation=measure(columns,angle,capacity,length,nullptr,first,last,true);
            ++trials;
            if (std::tie(variation.count,variation.end_count)>std::tie(best.count,best.end_count)) best=variation;
        }
    };
    for (int columns=1;columns<=floor_count(capacity*std::sqrt(2.));++columns) {
        for (int j=0;j<=angular_steps;++j) offer(columns,pi*.25*j/angular_steps);
        // At these angles the cross-band width is exactly the allowed width.
        const double ratio=capacity/std::hypot(double(columns),1.);
        if (ratio<=1.) {
            const double mean=std::atan2(1.,double(columns)), span=std::acos(ratio);
            for (double root : {mean-span,mean+span}) if (root>=0. && root<=pi*.25) {
                for (double choice : {root,root-8e-9,root+8e-9}) if (choice>=0. && choice<=pi*.25) offer(columns,choice);
            }
        }
        // The largest angle with a given row count maximizes the available
        // transverse margin in the part of the curve where the width decreases.
        const auto required = [&](double angle,int rows) {
            return columns*std::sin(angle)+std::cos(angle)+(rows-1.)/std::cos(angle);
        };
        for (int rows=1;rows<=floor_count(length);++rows) {
            double low=0.,high=pi*.25;
            if (required(high,rows)<=length || required(low,rows)>length) continue;
            for (int step=0;step<31;++step) {
                const double middle=(low+high)*.5;
                if (required(middle,rows)<=length) low=middle;
                else high=middle;
            }
            offer(columns,low);
        }
    }
    return best;
}

struct Packing {
    int x,y,count;
    Band vertical,horizontal;
};

Layout compose(const Packing& recipe) {
    Layout result;
    grid(result,0.,0.,recipe.x,recipe.y);
    for (auto t : build(recipe.vertical)) {
        t.x+=recipe.x;
        result.push_back(t);
    }
    for (const auto& t : build(recipe.horizontal)) result.push_back(tile(t.y,t.x+recipe.y,-t.angle));
    if (int(result.size())!=recipe.count) throw std::logic_error("L-frame expansion changed its count");
    return result;
}

Layout mirrored(Layout pose,double width,double length,int mode) {
    for (auto& t : pose) {
        if (mode&1) t=tile(width-t.x,t.y,-t.angle);
        if (mode&2) t=tile(t.x,length-t.y,-t.angle);
    }
    return pose;
}

std::pair<int,Layout> join(const Packing& core,const Layout& vertical,const Layout& horizontal,int cutoff) {
    std::vector<Edges> graph(vertical.size());
    for (int i=0;i<int(vertical.size());++i) for (int j=0;j<int(horizontal.size());++j) {
        if (!overlap(vertical[i],horizontal[j])) continue;
        auto& edges=graph[i];
        if (edges.count==int(edges.indexes.size())) throw std::logic_error("Too many cross-band conflicts");
        edges.indexes[edges.count++]=j;
    }
    const int available=core.x*core.y+int(vertical.size()+horizontal.size());
    Matching match(graph,int(horizontal.size()));
    const int removed=match.solve(available+1);
    const int count=available-removed;
    if (count<cutoff) return {count,{}};
    auto kept=match.independent_set(vertical,horizontal);
    grid(kept,0.,0.,core.x,core.y);
    if (int(kept.size())!=count) throw std::logic_error("The seam selection disagreed with its matching");
    return {count,std::move(kept)};
}

void extend(const std::vector<Packing>& frames,int n,double box,int steps,
            std::ofstream& log,std::ofstream& seeds) {
    const int cutoff=frames.front().count;
    int best=cutoff, models=0;
    std::size_t trials=0;
    Layout winner;
    std::string label;
    for (int k=0;k<std::min(28,int(frames.size()));++k) {
        const auto& base=frames[k];
        const auto loose=build(base.vertical);
        std::array<Layout,4> sides;
        for (int v=0;v<4;++v) {
            sides[v]=mirrored(loose,box-base.x,box,v);
            for (auto& t : sides[v]) t.x+=base.x;
        }
        for (double delta : {.37,.68,1.,1.24,1.58,2.,2.34,2.7}) {
            const double length=std::min(box,base.x+delta);
            const auto part=optimum(box-base.y,length,steps,trials,true);
            if (base.x*base.y+base.vertical.count+part.count<best) continue;
            const auto raw=build(part);
            for (int h=0;h<4;++h) {
                auto across=mirrored(raw,box-base.y,length,h);
                for (auto& t : across) t=tile(t.y,t.x+base.y,-t.angle);
                for (int v=0;v<4;++v) {
                    ++models;
                    auto [count,kept]=join(base,sides[v],across,best);
                    log << n << ',' << box << ',' << base.x << ',' << base.y << ',' << count << ','
                        << base.vertical.count << ',' << part.count << ',' << base.vertical.columns << ','
                        << part.columns << ',' << base.vertical.angle << ',' << part.angle << ','
                        << base.vertical.end_count+part.end_count << ',' << base.vertical.shift_start << ','
                        << base.vertical.shift_end << ',' << part.shift_start << ',' << part.shift_end << ','
                        << length-base.x << ',' << v << ',' << h << '\n';
                    if (kept.empty() || (count==best && !winner.empty() && side(kept)>=side(winner))) continue;
                    if (!feasible(kept,box,box,true)) throw std::logic_error("A seam finalist overlaps");
                    label="seam_"+std::to_string(k)+'_'+std::to_string(models);
                    best=count;
                    winner=std::move(kept);
                }
            }
        }
        log.flush();
    }
    if (!winner.empty()) {
        if (int(winner.size())>n) winner.erase(winner.begin()+n,winner.end());
        seeds << n << ' ' << box << ' ' << label << ' ' << winner.size() << '\n';
        for (const auto& t : winner) seeds << t.x << ' ' << t.y << ' ' << t.angle << '\n';
    }
    std::cout << "Seam search: " << models << " matching models, " << trials << " angle profiles, best " << best << '\n';
}

void check() {
    std::size_t work=0;
    const auto open=optimum(4.01,5.01,120,work);
    if (open.count!=20 || !feasible(build(open),4.01,5.01)) throw std::logic_error("Upright band control failed");
    const auto angled=measure(6,.43,6.,24.6);
    if (!angled.count || !feasible(build(angled),6.,24.6)) throw std::logic_error("Tilted band control failed");
    int hit=0;
    for (double angle : {.12,.23,.36,.48,.61}) for (int cols=2;cols<=10;++cols) {
        const auto sample=measure(cols,angle,cols+1.5,23.5);
        if (!sample.count || !feasible(build(sample),cols+1.5,23.5)) throw std::logic_error("Randomized-angle control failed");
        hit+=sample.end_count>0;
        for (auto [first,last] : {std::pair{0.,1.},{1.,0.},{.9,.45}}) {
            const auto sheared=measure(cols,angle,cols+1.5,23.5,nullptr,first,last,true);
            if (!sheared.count || !feasible(build(sheared),cols+1.5,23.5)) throw std::logic_error("Sheared-band control failed");
        }
    }
    if (!hit) throw std::logic_error("Controls did not exercise end fills");
    const auto short_wide=measure(2,pi*.25,20.83,3.,nullptr,0.,0.,true);
    if (!short_wide.count || !feasible(build(short_wide),20.83,3.)) throw std::logic_error("Short, wide band control failed");
    const Layout a{tile(1.5,.5,0.),tile(2.5,.5,0.)}, b{tile(2.5,.5,0.),tile(3.5,.5,0.)};
    const auto [count,kept]=join({1,1,0,{},{}},a,b,4);
    if (count!=4 || !feasible(kept,4.,1.)) throw std::logic_error("Band seam matching control failed");
    std::cout << "Upright band, 46 tilted band and 135 sheared band controls passed, including " << hit
              << " nonempty end fills in the original construction\n";
}

void run(int n,double box,int angular_steps,const std::string& log_path,const std::string& seed_path,
         bool shear,bool seam) {
    std::ofstream log(log_path),seeds(seed_path);
    if (!log || !seeds) throw std::runtime_error("Cannot open band-search outputs");
    log << "n,side,split_x,split_y,count,vertical_count,horizontal_count,v_width,h_width,v_angle,h_angle,end_tiles,"
        << "v_start,v_end,h_start,h_end,extension,v_mirror,h_mirror\n";
    log << std::setprecision(16);
    seeds << std::setprecision(17);
    std::vector<Packing> recipes;
    std::size_t trials=0;
    const int k=floor_count(box);
    for (int x=1;x<=k;++x) {
        const Band vertical=optimum(box-x,box,angular_steps,trials,shear);
        for (int y=1;y<=k;++y) {
            const Band horizontal=optimum(box-y,x,angular_steps,trials,shear);
            const int count=x*y+vertical.count+horizontal.count;
            recipes.push_back({x,y,count,vertical,horizontal});
            log << n << ',' << box << ',' << x << ',' << y << ',' << count << ',' << vertical.count << ','
                << horizontal.count << ',' << vertical.columns << ',' << horizontal.columns << ',' << vertical.angle
                << ',' << horizontal.angle << ',' << vertical.end_count+horizontal.end_count << ',' << vertical.shift_start
                << ',' << vertical.shift_end << ',' << horizontal.shift_start << ',' << horizontal.shift_end << ",0,0,0\n";
        }
        log.flush();
    }
    std::stable_sort(recipes.begin(),recipes.end(),[](auto a,auto b) { return a.count>b.count; });
    // At a fixed split the same geometry can be generated by many y cuts.
    // Give each x split one finalist before testing a second frame at it.
    std::vector<bool> used(k+1);
    std::vector<Packing> diverse,deferred;
    for (const auto& frame : recipes) {
        (used[frame.x] ? deferred : diverse).push_back(frame);
        used[frame.x]=true;
    }
    diverse.insert(diverse.end(),deferred.begin(),deferred.end());
    recipes=std::move(diverse);
    for (int j=0;j<std::min(16,int(recipes.size()));++j) {
        const auto& r=recipes[j];
        Layout placement=compose(r);
        if (!feasible(placement,box,box,true)) {
            std::cerr << "Frame " << r.x << ' ' << r.y << " V " << r.vertical.columns << ' ' << r.vertical.width
                      << ' ' << r.vertical.shift_start << ' ' << r.vertical.shift_end << " H " << r.horizontal.columns
                      << ' ' << r.horizontal.width << ' ' << r.horizontal.shift_start << ' ' << r.horizontal.shift_end << '\n';
            throw std::logic_error("An L-frame finalist overlaps");
        }
        if (int(placement.size())>n) placement.erase(placement.begin()+n,placement.end());
        seeds << n << ' ' << box << ' ' << "filled_" << j << '_' << r.x << '_' << r.y << ' ' << placement.size() << '\n';
        for (const auto& t : placement) seeds << t.x << ' ' << t.y << ' ' << t.angle << '\n';
    }
    std::cout << n << " at " << std::setprecision(14) << box << ": " << trials << " band parameter evaluations, "
              << recipes.size() << " frames, best count " << recipes.front().count << '\n';
    if (seam) extend(recipes,n,box,angular_steps,log,seeds);
}
}

int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string_view(argv[1])=="--check") { check(); return 0; }
        if (argc!=6 && (argc!=7 || (std::string_view(argv[6])!="--shear" && std::string_view(argv[6])!="--seam"))) {
            std::cerr << "Usage: filled_bands n cap angular_steps trials.csv seeds.txt [--shear|--seam]\n";
            return 2;
        }
        const double box=std::stod(argv[2]);
        const int steps=std::stoi(argv[3]);
        if (!(box>=4. && box<35.) || steps<16 || steps>5000) throw std::invalid_argument("Invalid band-search limits");
        run(std::stoi(argv[1]),box,steps,argv[4],argv[5],argc==7,argc==7 && std::string_view(argv[6])=="--seam");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
