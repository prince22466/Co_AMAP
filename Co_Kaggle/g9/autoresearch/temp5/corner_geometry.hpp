#pragma once

#include <set>

#include "layer_matching.hpp"
#include "packing_geometry.hpp"

namespace corner_packing {
using namespace packing;
constexpr double pitch = 1.+8e-9;
constexpr double border = 2e-8;
constexpr int wings = 30;
constexpr int width = 2*wings+1;

inline bool cross_conflict(const Tile& a,const Tile& b,double slack) {
    const double dx = b.x-a.x,dy = b.y-a.y;
    if (std::max(std::abs(dx),std::abs(dy))>=a.half+b.half+guard) return false;
    const double cosine = a.c*b.c+a.s*b.s, sine = a.c*b.s-a.s*b.c;
    const double limit = (1+std::abs(cosine)+std::abs(sine))/2+guard-slack;
    return std::abs(a.c*dx+a.s*dy)<limit && std::abs(-a.s*dx+a.c*dy)<limit &&
           std::abs(b.c*dx+b.s*dy)<limit && std::abs(-b.s*dx+b.c*dy)<limit;
}

struct Lattice {
    Layout tiles;
    std::array<int,width*width> indexes;
    double box,c,s,dx,dy,spacing;

    Lattice(double side,double angle,double px,double py,double pitch_xy = pitch)
        : box(side),c(std::cos(angle)),s(std::sin(angle)),dx(px),dy(py),spacing(pitch_xy) {
        indexes.fill(-1);
        const double half = (std::abs(c)+std::abs(s))/2;
        for (int u=-wings;u<=wings;++u) for (int v=-wings;v<=wings;++v) {
            const double x = box/2+spacing*((u+dx)*c-(v+dy)*s);
            const double y = box/2+spacing*((u+dx)*s+(v+dy)*c);
            if (std::min(x,y)<half+border || std::max(x,y)>box-half-border) continue;
            indexes[(u+wings)*width+v+wings] = int(tiles.size());
            tiles.push_back({x,y,angle,c,s,half});
        }
    }

    Edges conflicts(const Tile& a,double slack) const {
        Edges links;
        const double x = (a.x-box/2)/spacing, y = (a.y-box/2)/spacing;
        const int u = int(std::lround(x*c+y*s-dx));
        const int v = int(std::lround(-x*s+y*c-dy));
        for (int i=std::max(-wings,u-2);i<=std::min(wings,u+2);++i) {
            for (int j=std::max(-wings,v-2);j<=std::min(wings,v+2);++j) {
                const int id = indexes[(i+wings)*width+j+wings];
                if (id<0 || !cross_conflict(a,tiles[id],slack)) continue;
                if (links.count==int(links.indexes.size())) throw std::logic_error("Too many lattice conflicts");
                links.indexes[links.count++] = id;
            }
        }
        return links;
    }
};

struct Corners {
    Layout pool;
    std::vector<std::vector<int>> partitions;

    explicit Corners(double box,bool stair = false) {
        std::vector<int> group;
        for (int sx : {0,1}) for (int sy : {0,1}) {
            for (double x = .5+border;x<=box-.5-border;x+=pitch) {
                for (double y = .5+border;y<=box-.5-border;y+=pitch) {
                    pool.push_back(tile(sx ? box-x : x,sy ? box-y : y,0.));
                    group.push_back(2*sx+sy);
                }
            }
        }
        const auto boundary = [box](double position) { return std::round(position)+(box-std::floor(box))/2; };
        const std::pair<double,double> sides[] = {{.20,.20},{.37,.37},{.5,.5},{.63,.63},{.80,.80},
            {.25,.63},{.63,.25},{.37,.80},{.80,.37},{.24,.76},{.76,.24}};
        std::set<std::vector<int>> seen;
        const auto add = [&](double y,double lower,double upper,double lower_slope,double upper_slope) {
            std::vector<int> selected;
            for (int id=0;id<int(pool.size());++id) {
                const auto& t = pool[id];
                const int vertical = group[id]%2,horizontal = group[id]/2;
                const double slope = vertical ? upper_slope : lower_slope;
                const double offset = t.y-y;
                const double cut = boundary(std::clamp(box*(vertical ? upper : lower)+slope*offset,1.,box-1.));
                if ((vertical ? t.y-.5>=y : t.y+.5<=y) &&
                    (horizontal ? t.x-.5>=cut : t.x+.5<=cut)) selected.push_back(id);
            }
            if (!stair || seen.insert(selected).second) partitions.push_back(std::move(selected));
        };
        for (double py : {.21,.36,.52,.67,.82}) for (auto [lower,upper] : sides) {
            const double y = boundary(py*box);
            add(y,lower,upper,0.,0.);
            if (stair) for (double slope : {-.68,-.34,.34,.68}) {
                add(y,lower,upper,slope,slope);
                add(y,lower,upper,slope,-slope);
            }
        }
    }
};

inline bool legal(const Layout& pose,double box) {
    if (side(pose)>box) return false;
    for (int i=0;i<int(pose.size());++i) for (int j=0;j<i;++j) {
        if (conflict(pose[i],pose[j])) return false;
    }
    return true;
}

} // namespace corner_packing
