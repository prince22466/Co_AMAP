#include "packing_geometry.hpp"

#include <cstdint>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace {
using packing::Layout;
using packing::Tile;
constexpr double margin = 2e-8;
constexpr double radius = packing::distance_limit;
constexpr double epsilon = 1e-12;

struct Point {
    double x, y;
    Point operator+(Point other) const { return {x+other.x,y+other.y}; }
    Point operator-(Point other) const { return {x-other.x,y-other.y}; }
    Point operator*(double k) const { return {x*k,y*k}; }
    double dot(Point other) const { return x*other.x+y*other.y; }
    Point perp() const { return {-y,x}; }
};

struct Range {
    double low, high;
    bool clip(double origin, double speed, double lower, double upper) {
        if (std::abs(speed)<epsilon) {
            return origin>=lower-epsilon && origin<=upper+epsilon;
        }
        double a = (lower-origin)/speed, b = (upper-origin)/speed;
        if (a>b) std::swap(a,b);
        low = std::max(low,a);
        high = std::min(high,b);
        return low<=high+epsilon;
    }
};

struct Obstacle {
    Point center;
    std::array<Point,4> axes;
    double reach;

    bool clip(Range& t, Point start, Point delta) const {
        Point offset = start-center;
        for (auto axis : axes) {
            if (!t.clip(offset.dot(axis),delta.dot(axis),-reach,reach)) return false;
        }
        return true;
    }
};

struct Segment { Point start, delta; };

struct Cells {
    int width;
    std::vector<std::vector<int>> bins;

    Cells(const Layout& pose, double box) : width(int(box/radius)+1), bins(width*width) {
        for (int i=0; i<int(pose.size()); ++i) {
            bins[int(pose[i].y/radius)*width+int(pose[i].x/radius)].push_back(i);
        }
    }

    template <class Visitor>
    bool visit(Point p, int reach, Visitor visit_index) const {
        const int x = int(p.x/radius), y = int(p.y/radius);
        for (int row=std::max(0,y-reach); row<=std::min(width-1,y+reach); ++row) {
            for (int col=std::max(0,x-reach); col<=std::min(width-1,x+reach); ++col) {
                for (int i : bins[row*width+col]) if (!visit_index(i)) return false;
            }
        }
        return true;
    }
};

double move_size(const Tile& a, const Tile& b) {
    return std::hypot(a.x-b.x,a.y-b.y)
        + .42*std::abs(std::remainder(a.angle-b.angle,packing::pi/2));
}

void store(double* out, const Tile& item) {
    out[0] = item.x;
    out[1] = item.y;
    out[2] = item.angle;
}

std::uint64_t key(const Tile& tile) {
    const auto x = std::uint64_t(std::llround(tile.x/.042));
    const auto y = std::uint64_t(std::llround(tile.y/.042));
    const auto a = std::uint64_t(std::llround((tile.angle+packing::pi/4)/.034));
    return (x<<32)|(y<<16)|a;
}

bool compatible(const Tile& a, const Tile& b) {
    const double x = a.x-b.x, y = a.y-b.y;
    return x*x+y*y>=1.-epsilon && !packing::conflict(a,b);
}

double overlap(const Tile& a, const Tile& b, double slack) {
    const double x = a.x-b.x, y = a.y-b.y;
    if (x*x+y*y<(1-slack)*(1-slack)) return slack;
    const double c = a.c*b.c+a.s*b.s;
    const double s = a.c*b.s-a.s*b.c;
    const double support = .5*(1+std::abs(c)+std::abs(s))+packing::guard;
    const double projection = std::max({std::abs(a.c*x+a.s*y),std::abs(-a.s*x+a.c*y),
                                        std::abs(b.c*x+b.s*y),std::abs(-b.s*x+b.c*y)});
    return std::max(0.,support-projection);
}

struct Link { int index; double gap; };
struct Triplet { double gap; int first, second; std::array<double,9> poses; };

double triple(const Layout& choices, double* win, double ceiling, std::uint64_t& links) {
    const bool relaxed = ceiling>0.;
    double best = relaxed ? ceiling : 1.;
    std::vector<std::vector<Link>> earlier(choices.size());
    for (int i=0; i<int(choices.size()); ++i) {
        for (int j=0; j<i; ++j) {
            ++links;
            const double ij = relaxed ? overlap(choices[i],choices[j],best)
                                      : double(!compatible(choices[i],choices[j]));
            if (ij>=best) continue;
            const auto& left = earlier[i];
            const auto& right = earlier[j];
            auto a = left.begin(), b = right.begin();
            while (a!=left.end() && b!=right.end()) {
                if (a->index==b->index) {
                    const double gap = std::max({a->gap,b->gap,ij});
                    if (gap<best) {
                        best = gap;
                        store(win,choices[i]);
                        store(win+3,choices[j]);
                        store(win+6,choices[a->index]);
                        if (best==0.) return 0.;
                    }
                    ++a;
                    ++b;
                } else if (a->index<b->index) {
                    ++a;
                } else {
                    ++b;
                }
            }
            if (ij<best) earlier[i].push_back({j,ij});
        }
    }
    return best;
}
}  // namespace

// Each output row is a blocker index and a legal replacement pose.
extern "C" int contact_ejections(const double* input, int n, double box,
                                 const double* angles, int angle_count,
                                 double* result, int requested, double* win,
                                 int* removed, std::uint64_t* stats, int pairwise,
                                 double* nearby, int keep, double slack, int* retained) {
    Layout pose;
    for (int i=0; i<n; ++i) pose.push_back(packing::tile(input[3*i],input[3*i+1],input[3*i+2]));
    Cells cells(pose,box);
    std::vector<Layout> proposals(n);
    std::vector<std::unordered_set<std::uint64_t>> seen(n);
    std::map<std::pair<int,int>,Layout> mutual;
    std::unordered_map<int,std::unordered_set<std::uint64_t>> mutual_seen;
    std::fill(stats,stats+7,0);
    removed[0] = -2;
    removed[1] = -1;
    *retained = 0;
    for (int k=0; k<angle_count; ++k) {
        Tile probe = packing::tile(0,0,angles[k]);
        const double lower = probe.half+margin, upper = box-lower;
        if (lower>upper) continue;
        const Point horizontal{probe.c,probe.s};
        std::vector<Obstacle> obstacles;
        for (const auto& fixed : pose) {
            const Point normal{fixed.c,fixed.s};
            const double reach = .5*(1+std::abs(horizontal.dot(normal))
                +std::abs(horizontal.dot(normal.perp())))+margin;
            obstacles.push_back({{fixed.x,fixed.y}, {horizontal,horizontal.perp(),normal,normal.perp()},reach});
        }

        auto test = [&](Point center) {
            ++stats[0];
            probe.x = std::clamp(center.x,lower,upper);
            probe.y = std::clamp(center.y,lower,upper);
            int blocker = -1, second = -1;
            const bool clear = cells.visit(center,1,[&](int i) {
                if (!packing::conflict(probe,pose[i])) return true;
                if (blocker<0) blocker = i;
                else if (pairwise && second<0) second = i;
                else return false;
                return true;
            });
            if (!clear) return false;
            if (blocker<0) {
                ++stats[1];
                removed[0] = -1;
                store(win,probe);
                return true;
            }
            if (second>=0) {
                ++stats[4];
                if (blocker>second) std::swap(blocker,second);
                if (mutual_seen[n*blocker+second].insert(key(probe)).second) {
                    mutual[{blocker,second}].push_back(probe);
                    ++stats[5];
                }
                return false;
            }
            ++stats[2];
            if (!pairwise && move_size(probe,pose[blocker])<.016) return false;
            auto& alternatives = proposals[blocker];
            for (const auto& alternative : alternatives) {
                if (compatible(probe,alternative)) {
                    removed[0] = blocker;
                    store(win,probe);
                    store(win+3,alternative);
                    return true;
                }
            }
            if (seen[blocker].insert(key(probe)).second) {
                alternatives.push_back(probe);
                ++stats[3];
            }
            return false;
        };
        for (double x : {lower,upper}) {
            for (double y : {lower,upper}) if (test({x,y})) return 0;
        }
        for (int i=0; i<n; ++i) {
            const auto& obstacle = obstacles[i];
            std::vector<Segment> edges;
            for (auto axis : obstacle.axes) {
                for (double sign : {-1.,1.}) {
                    Point start = obstacle.center+axis*(obstacle.reach*sign);
                    Point direction = axis.perp();
                    Range t{-radius,radius};
                    if (!obstacle.clip(t,start,direction)
                        || !t.clip(start.x,direction.x,lower,upper)
                        || !t.clip(start.y,direction.y,lower,upper)) continue;
                    const Point first = start+direction*t.low, second = start+direction*t.high;
                    if (test(first)||test(second)) return 0;
                    edges.push_back({first,second-first});
                }
            }
            const bool finished = !cells.visit(obstacle.center,2,[&](int j) {
                if (j<=i) return true;
                Point diff = obstacle.center-obstacles[j].center;
                if (diff.dot(diff)>4*radius*radius) return true;
                for (auto edge : edges) {
                    Range t{0,1};
                    if (!obstacles[j].clip(t,edge.start,edge.delta)) continue;
                    if (t.low>epsilon && t.low<1-epsilon && test(edge.start+edge.delta*t.low)) return false;
                    if (t.high>epsilon && t.high<1-epsilon && test(edge.start+edge.delta*t.high)) return false;
                }
                return true;
            });
            if (finished) return 0;
        }
    }
    std::vector<Triplet> relaxed;
    for (auto& [blockers,both] : mutual) {
        const auto [i,j] = blockers;
        const auto& first = proposals[i];
        const auto& second = proposals[j];
        both.insert(both.end(),first.begin(),first.end());
        both.insert(both.end(),second.begin(),second.end());
        Triplet candidate{0.,i,j,{}};
        candidate.gap = triple(both,candidate.poses.data(),slack,stats[6]);
        if (candidate.gap==0.) {
            removed[0] = i;
            removed[1] = j;
            std::copy(candidate.poses.begin(),candidate.poses.end(),win);
            return 0;
        }
        if (keep && candidate.gap<slack) relaxed.push_back(candidate);
    }
    if (keep) {
        std::stable_sort(relaxed.begin(),relaxed.end(),[](const Triplet& a,const Triplet& b) {
            return a.gap<b.gap;
        });
        *retained = std::min(int(relaxed.size()),keep);
        for (int k=0; k<*retained; ++k) {
            auto out = nearby+12*k;
            const auto& candidate = relaxed[k];
            out[0] = candidate.first;
            out[1] = candidate.second;
            out[2] = candidate.gap;
            std::copy(candidate.poses.begin(),candidate.poses.end(),out+3);
        }
    }

    // Alternate regions before adding several choices for the same blocker.
    std::vector<std::pair<double,int>> priority;
    for (int i=0; i<n; ++i) {
        auto& choices = proposals[i];
        if (pairwise) {
            choices.erase(std::remove_if(choices.begin(),choices.end(),[&](const Tile& a) {
                return move_size(a,pose[i])<.016;
            }),choices.end());
        }
        if (choices.empty()) continue;
        std::stable_sort(choices.begin(),choices.end(),[&](const Tile& a,const Tile& b) {
            return move_size(a,pose[i])>move_size(b,pose[i]);
        });
        priority.push_back({-move_size(choices.front(),pose[i]),i});
    }
    std::sort(priority.begin(),priority.end());
    int output = 0;
    for (std::size_t rank=0; output<requested; ++rank) {
        int added = 0;
        for (auto [displacement,blocker] : priority) {
            if (rank>=proposals[blocker].size()) continue;
            result[4*output] = blocker;
            store(result+4*output+1,proposals[blocker][rank]);
            ++added;
            if (++output==requested) break;
        }
        if (!added) break;
    }
    return output;
}
