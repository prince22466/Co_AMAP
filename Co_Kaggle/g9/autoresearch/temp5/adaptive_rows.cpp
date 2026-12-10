// Fill around fixed tilted squares with independently positioned upright rows.
#include <iomanip>
#include <iostream>
#include <string_view>
#include <tuple>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace {
using namespace packing;
constexpr double room = 1.3e-8;
constexpr double pitch = 1. + 4e-9;
constexpr double row_gap = 1. + 2e-9;

struct Interval { double low, high; };

bool clip(Interval& interval,double scale,double offset,double radius) {
    if (std::abs(scale)<1e-14) return std::abs(offset)<=radius;
    const double a = (-radius-offset)/scale, b = (radius-offset)/scale;
    interval.low = std::max(interval.low,std::min(a,b));
    interval.high = std::min(interval.high,std::max(a,b));
    return interval.low<=interval.high;
}

std::vector<Interval> forbidden(const Layout& tilted,double y) {
    std::vector<Interval> occupied;
    for (const auto& t : tilted) {
        const double radius = t.half+.5+room, dy = y-t.y;
        if (std::abs(dy)>radius) continue;
        Interval x{-radius,radius};
        if (clip(x,t.c,t.s*dy,radius) && clip(x,-t.s,t.c*dy,radius)) {
            occupied.push_back({t.x+x.low,t.x+x.high});
        }
    }
    std::sort(occupied.begin(),occupied.end(),[](auto a,auto b) { return a.low<b.low; });
    std::vector<Interval> merged;
    for (const auto& interval : occupied) {
        if (!merged.empty() && interval.low<=merged.back().high) {
            merged.back().high = std::max(merged.back().high,interval.high);
        } else merged.push_back(interval);
    }
    return merged;
}

int fill_row(const std::vector<Interval>& forbidden,double left,double right,double y,Layout* out = nullptr) {
    double x = left+.5+room;
    const double last = right-.5-room;
    int total = 0;
    const auto fill_to = [&](double end) {
        if (x>end) return;
        const int count = 1+int(std::floor((end-x)/pitch));
        if (out) for (int i=0;i<count;++i) out->push_back(tile(x+i*pitch,y,0.));
        total += count;
        x += count*pitch;
    };
    for (const auto& [low,high] : forbidden) {
        if (high+room<x) continue;
        if (x>last || low>last+room) break;
        fill_to(low-room);
        x = std::max(x,high+room);
    }
    fill_to(last);
    return total;
}

struct Schedule {
    double box;
    std::vector<double> levels;
    std::vector<int> previous;
    std::vector<std::vector<Interval>> obstacles;

    Schedule(const Layout& tilted,double length,double step) : box(length) {
        const double bottom = .5+room, top = box-bottom;
        for (double y=bottom;y<=top;y+=step) levels.push_back(y);
        const auto add = [&](double y) {
            if (y>=bottom && y<=top) levels.push_back(y);
        };
        for (int k=0;k*pitch<=top-bottom;++k) {
            add(bottom+k*pitch);
            add(top-k*pitch);
        }
        // Keep wall contact levels and propagated horizontal tangencies that a
        // uniform sampling step might miss.
        for (const auto& t : tilted) for (double end : {t.y-t.half-.5-room,t.y+t.half+.5+room}) {
            for (int k=-int(box);k<=int(box);++k) {
                add(end+k*pitch-room);
                add(end+k*pitch+room);
            }
        }
        std::sort(levels.begin(),levels.end());
        levels.erase(std::unique(levels.begin(),levels.end(),[](double a,double b) { return b-a<1e-10; }),
                     levels.end());
        for (int i=0, cursor=0;i<int(levels.size());++i) {
            while (cursor<i && levels[i]-levels[cursor]>=row_gap) ++cursor;
            previous.push_back(cursor);
            obstacles.push_back(forbidden(tilted,levels[i]));
        }
    }

    std::pair<int,Layout> rows(double left,double right,bool collect,double bottom=0.,double top=-1.) const {
        if (top<0.) top=box;
        const int first = int(std::lower_bound(levels.begin(),levels.end(),bottom+.5+room)-levels.begin());
        const int last = int(std::upper_bound(levels.begin(),levels.end(),top-.5-room)-levels.begin());
        if (first>=last) return {0,{}};
        std::vector<int> best(last-first+1);
        std::vector<bool> take(collect ? last-first : 0);
        for (int i=first;i<last;++i) {
            const int chosen = fill_row(obstacles[i],left,right,levels[i])+best[std::max(0,previous[i]-first)];
            const int j = i-first;
            best[j+1] = std::max(chosen,best[j]);
            if (collect) take[j] = chosen>best[j];
        }
        Layout packed;
        if (collect) {
            for (int i=last-1;i>=first;) {
                if (take[i-first]) {
                    fill_row(obstacles[i],left,right,levels[i],&packed);
                    i = previous[i]-1;
                } else --i;
            }
            if (int(packed.size())!=best.back()) throw std::logic_error("Schedule reconstruction changed the count");
        }
        return {best.back(),std::move(packed)};
    }
};

struct Result {
    Layout pose;
    int rows = 0, split_models = 0, levels = 0, axis = 0;
    double cut = 0.;
};

Layout transpose(Layout pose) {
    for (auto& t : pose) t = tile(t.y,t.x,-t.angle);
    return pose;
}

Result fill(const Layout& original,double box,double step,int cuts) {
    Result result;
    int best = -1;
    for (int axis : {0,1}) {
        const Layout tilted = axis ? transpose(original) : original;
        const Schedule schedule(tilted,box,step);
        result.levels += int(schedule.levels.size());
        int local = schedule.rows(0.,box,false).first;
        double split = 0.;
        for (int j=0;j<cuts;++j) {
            const double cut = std::floor(box/2.)+double(j/3-cuts/6)+(j%3)*(box-std::floor(box))/2;
            if (cut<2. || cut>box-2.) continue;
            ++result.split_models;
            const int count = schedule.rows(0.,cut,false).first+schedule.rows(cut,box,false).first;
            if (count>local) { local=count; split=cut; }
        }
        if (local<=best) continue;
        best = local;
        result.axis = axis;
        result.cut = split;
        result.rows = local;
        Layout packed;
        if (split>0.) {
            packed = schedule.rows(0.,split,true).second;
            const auto upper = schedule.rows(split,box,true).second;
            packed.insert(packed.end(),upper.begin(),upper.end());
        } else packed = schedule.rows(0.,box,true).second;
        if (axis) packed = transpose(std::move(packed));
        packed.insert(packed.end(),original.begin(),original.end());
        result.pose = std::move(packed);
    }
    return result;
}

Layout mirror(Layout pose,double box) {
    for (auto& t : pose) t = tile(box-t.x,t.y,-t.angle);
    return pose;
}

bool exchange(const Layout& pose,const Layout& layer,double left,double bottom,double right,double top,
              Layout& result) {
    if (layer.empty()) return false;
    Layout original, outside;
    for (const auto& t : pose) {
        if (std::abs(t.angle)<.035 && t.x>left-.72 && t.x<right+.72 && t.y>bottom-.72 && t.y<top+.72)
            original.push_back(t);
        else outside.push_back(t);
    }
    std::vector<Edges> graph(original.size());
    for (int i=0;i<int(original.size());++i) for (int j=0;j<int(layer.size());++j) {
        if (!conflict(original[i],layer[j])) continue;
        auto& edges = graph[i];
        if (edges.count==int(edges.indexes.size())) throw std::logic_error("Too many cross-row conflicts");
        edges.indexes[edges.count++] = j;
    }
    Matching match(graph,int(layer.size()));
    if (match.solve(int(layer.size()))==int(layer.size())) return false;
    result = match.independent_set(original,layer);
    result.insert(result.end(),outside.begin(),outside.end());
    return true;
}

Result refill(const Layout& pose,double box,double step,double stride) {
    Result result;
    result.pose = pose;
    for (int direction=0;direction<4;++direction) {
        const Layout working = (direction&1) ? transpose(pose) : pose;
        const Layout mirrored = (direction&2) ? mirror(working,box) : working;
        Layout tilted;
        for (const auto& t : mirrored) if (std::abs(t.angle)>=.035) tilted.push_back(t);
        const Schedule schedule(tilted,box,step);
        result.levels += int(schedule.levels.size());
        for (auto [width,height] : {std::pair{3.,4.},{5.,5.},{6.,8.},{8.,6.},{10.,10.}}) {
            if (std::max(width,height)>box) continue;
            for (double x=0.;x<box-width+stride;x+=stride) for (double y=0.;y<box-height+stride;y+=stride) {
                const double left = std::max(0.,std::min(x,box-width-1e-6));
                const double bottom = std::max(0.,std::min(y,box-height-1e-6));
                // Give a stripe slightly more than an integer width so wall clearance
                // does not cost it a whole column or row.
                const double right = std::min(box,left+width+1e-6), top = std::min(box,bottom+height+1e-6);
                const auto [used,layer] = schedule.rows(left,right,true,bottom,top);
                if (!used) continue;
                ++result.split_models;
                Layout candidate;
                if (!exchange(mirrored,layer,left,bottom,right,top,candidate)) continue;
                if (candidate.size()<=result.pose.size()) continue;
                if (direction&2) candidate = mirror(std::move(candidate),box);
                if (direction&1) candidate = transpose(std::move(candidate));
                result.rows = used;
                result.axis = direction;
                result.pose = std::move(candidate);
                return result;
            }
        }
    }
    return result;
}

bool legal(const Layout& pose,double box) {
    for (int i=0;i<int(pose.size());++i) {
        const auto& t = pose[i];
        if (std::min(t.x,t.y)<t.half-1e-10 || std::max(t.x,t.y)+t.half>box+1e-10) return false;
        for (int j=0;j<i;++j) if (conflict(t,pose[j])) return false;
    }
    return true;
}

void check() {
    const auto grid = fill({},5.01,.01,9);
    if (grid.pose.size()!=25 || !legal(grid.pose,5.01)) throw std::logic_error("Grid control failed");
    const Layout tilted{tile(2.07,2.38,.26),tile(3.76,3.44,-.41)};
    const auto example = fill(tilted,6.11,.007,12);
    if (example.rows==0 || !legal(example.pose,6.11)) throw std::logic_error("Nonuniform control failed");
    Schedule schedule(tilted,6.11,.04);
    schedule.levels = {.51,.68,.91,1.52,1.71,2.38,2.66,3.54,4.05,4.61,5.08,5.54};
    schedule.obstacles.clear();
    schedule.previous.clear();
    for (double y : schedule.levels) {
        schedule.obstacles.push_back(forbidden(tilted,y));
        schedule.previous.push_back(int(std::upper_bound(schedule.levels.begin(),schedule.levels.end(),y-row_gap)
                                        -schedule.levels.begin()));
    }
    const double cut = 1.55;
    int best = 0;
    for (int mask=0;mask<(1<<schedule.levels.size());++mask) {
        double last = -2.;
        int count = 0;
        for (int i=0;i<int(schedule.levels.size());++i) {
            if (!((mask>>i)&1)) continue;
            const double y = schedule.levels[i];
            if (y-last<row_gap) { count=-1; break; }
            count += fill_row(schedule.obstacles[i],0.,cut,y);
            last = y;
        }
        best = std::max(best,count);
    }
    if (best!=schedule.rows(0.,cut,true).first) throw std::logic_error("Schedule disagrees with exhaustive choices");
    Layout missing = grid.pose;
    missing.erase(missing.begin()+7);
    const auto repaired = refill(missing,5.01,.01,1.05);
    if (repaired.pose.size()!=25 || !legal(repaired.pose,5.01)) throw std::logic_error("Row exchange control failed");
    std::cout << "Upright grid, tilted geometry, exact exchange and exhaustive 4096-schedule controls passed\n";
}

void run(const std::string& input,const std::string& stats,const std::string& output,double step,int cuts,double stride) {
    std::ifstream source(input);
    std::ofstream log(stats),seeds(output);
    if (!source || !log || !seeds) throw std::runtime_error("Cannot open row-search files");
    log << "n,box,label,source_count,rows,total,axis,cut,levels,split_models,side\n" << std::setprecision(16);
    seeds << std::setprecision(17);
    int n,count,finished = 0;
    double box;
    std::string name;
    while (source >> n >> box >> name >> count) {
        Layout tilted;
        for (int i=0;i<count;++i) {
            double x,y,angle;
            if (!(source>>x>>y>>angle)) throw std::runtime_error("Incomplete tilted skeleton");
            tilted.push_back(tile(x,y,angle));
        }
        if (!legal(tilted,box)) throw std::runtime_error("Fixed tilts overlap or leave the box: "+name);
        auto candidate = stride>0. ? refill(tilted,box,step,stride) : fill(tilted,box,step,cuts);
        if (!legal(candidate.pose,box)) throw std::logic_error("Row search returned overlapping squares: "+name);
        log << n << ',' << box << ',' << name << ',' << count << ',' << candidate.rows << ',' << candidate.pose.size()
            << ',' << candidate.axis << ',' << candidate.cut << ',' << candidate.levels << ',' << candidate.split_models
            << ',' << side(candidate.pose) << '\n';
        log.flush();
        if (int(candidate.pose.size())>=n-2) {
            if (int(candidate.pose.size())>n) candidate.pose.erase(candidate.pose.begin()+n,candidate.pose.end());
            seeds << n << ' ' << box << ' ' << name << ' ' << candidate.pose.size() << '\n';
            for (const auto& t : candidate.pose) seeds << t.x << ' ' << t.y << ' ' << t.angle << '\n';
        }
        if (++finished%30==0) std::cout << "Finished " << finished << " skeletons\n" << std::flush;
    }
    std::cout << "Finished " << finished << " skeletons\n";
}
}

int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string_view(argv[1])=="--check") { check(); return 0; }
        if (argc!=6 && (argc!=7 || std::string_view(argv[5])!="--exchange")) {
            std::cerr << "Usage: adaptive_rows skeletons.txt trials.csv seeds.txt row_step cuts\n";
            std::cerr << "       adaptive_rows donors.txt trials.csv seeds.txt row_step --exchange stride\n";
            return 2;
        }
        const double step = std::stod(argv[4]);
        const int cuts = argc==6 ? std::stoi(argv[5]) : 0;
        const double stride = argc==7 ? std::stod(argv[6]) : 0.;
        if (!(step>0. && step<.3) || cuts<0 || cuts>65 || (argc==7 && !(stride>.01))) {
            throw std::invalid_argument("Invalid schedule budget");
        }
        run(argv[1],argv[2],argv[3],step,cuts,stride);
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
