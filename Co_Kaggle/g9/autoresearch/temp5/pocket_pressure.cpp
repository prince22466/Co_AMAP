// Pair pressure with an exact piecewise-linear wall profile during continuation.
#include "size_pressure.cpp"
#include <array>

namespace {
struct Vertex {
    double xy[2], turn[2], grow[2];
};

struct Contact {
    double depth = 0., normal = 0., tangent = 0., turn = 0., grow = 0.;
    int knot = 0;
    double next = 0.;
};

struct Blend {
    double offset,slope;
    int left;
    double next;
};

Blend wall_at(const double* wall, int count, double pitch, double x) {
    if (x<=0.) return {wall[0],0.,0,0.};
    if (x>=pitch*(count-1)) return {wall[count-1],0.,count-1,0.};
    const int left=int(x/pitch);
    const double slope=(wall[left+1]-wall[left])/pitch;
    return {wall[left]+slope*(x-left*pitch),slope,left,x/pitch-left};
}

Contact contact(const std::array<Vertex,4>& vertices, int axis, double sign, double base,
                const double* wall, int count, double pitch) {
    Contact best;
    const int tangent=1-axis;
    for (const auto& v : vertices) {
        const auto [offset,slope,knot,next]=wall_at(wall,count,pitch,v.xy[tangent]);
        const double depth=sign*v.xy[axis]-base-offset;
        if (depth>best.depth) {
            best={depth,sign,-slope,sign*v.turn[axis]-slope*v.turn[tangent],
                  sign*v.grow[axis]-slope*v.grow[tangent],knot,next};
        }
    }
    for (int i=0;i<4;++i) {
        const auto& a=vertices[i];
        const auto& b=vertices[(i+1)%4];
        const double across=b.xy[tangent]-a.xy[tangent];
        if (std::abs(across)<1e-13) continue;
        const double lo=std::min(a.xy[tangent],b.xy[tangent]);
        const double hi=std::max(a.xy[tangent],b.xy[tangent]);
        const int from=std::max(0,int(std::floor(lo/pitch))+1);
        const int to=std::min(count-1,int(std::ceil(hi/pitch))-1);
        const double slope=(b.xy[axis]-a.xy[axis])/across;
        for (int knot=from;knot<=to;++knot) {
            const double phase=(knot*pitch-a.xy[tangent])/across;
            const double point=a.xy[axis]+phase*(b.xy[axis]-a.xy[axis]);
            const double depth=sign*point-base-wall[knot];
            if (depth>best.depth) {
                const double turn=(1.-phase)*(a.turn[axis]-slope*a.turn[tangent])
                                  +phase*(b.turn[axis]-slope*b.turn[tangent]);
                const double grow=(1.-phase)*(a.grow[axis]-slope*a.grow[tangent])
                                  +phase*(b.grow[axis]-slope*b.grow[tangent]);
                best={depth,sign,-sign*slope,sign*turn,sign*grow,knot,0.};
            }
        }
    }
    return best;
}
} // namespace

static double pocket_energy(
    const double* pose, const double* sizes, int n, double box, double clearance,
    const double* walls, int count, double* gradient, double* size_gradient, double* worst,
    double* wall_gradient) {
    if (!wall_gradient && std::all_of(walls,walls+4*count,[](double v){return v==0.;})) {
        return packing_size_energy(pose,sizes,n,box,clearance,gradient,size_gradient,worst);
    }
    if (wall_gradient) std::fill(wall_gradient,wall_gradient+4*count,0.);
    double energy=size_energy(pose,sizes,n,box,clearance,gradient,size_gradient,worst,false);
    const double pitch=box/(count-1);
    std::array<double,4> innermost;
    for (int wall=0;wall<4;++wall) {
        innermost[wall]=*std::min_element(walls+wall*count,walls+(wall+1)*count);
    }
    constexpr double offsets[4][2]={{-.5,-.5},{.5,-.5},{.5,.5},{-.5,.5}};
    for (int i=0;i<n;++i) {
        const auto* tile=pose+3*i;
        const auto [c,s]=workspace.axes[i];
        const double extent=(std::abs(c)+std::abs(s))*sizes[i]*.5;
        const double tails[4]={extent-tile[0],extent+tile[0]-box,extent-tile[1],extent+tile[1]-box};
        bool near=false;
        for (int wall=0;wall<4;++wall) near |= tails[wall]>innermost[wall];
        if (!near) continue;
        std::array<Vertex,4> vertices;
        for (int corner=0;corner<4;++corner) {
            const auto& [x,y]=offsets[corner];
            const double a=c*x-s*y, b=s*x+c*y;
            vertices[corner]={{tile[0]+sizes[i]*a,tile[1]+sizes[i]*b},
                              {-sizes[i]*b,sizes[i]*a},{a,b}};
        }
        for (int wall=0;wall<4;++wall) {
            if (tails[wall]<=innermost[wall]) continue;
            const int axis=wall/2;
            const double sign=wall%2 ? 1. : -1.;
            const auto hit=contact(vertices,axis,sign,sign>0. ? box : 0.,walls+wall*count,count,pitch);
            energy+=hit.depth*hit.depth;
            *worst=std::max(*worst,hit.depth);
            const double weight=2.*hit.depth;
            gradient[3*i+axis]+=weight*hit.normal;
            gradient[3*i+(1-axis)]+=weight*hit.tangent;
            gradient[3*i+2]+=weight*hit.turn;
            size_gradient[i]+=weight*hit.grow;
            if (wall_gradient) {
                wall_gradient[wall*count+hit.knot]-=weight*(1.-hit.next);
                if (hit.next>0.) wall_gradient[wall*count+hit.knot+1]-=weight*hit.next;
            }
        }
    }
    return energy;
}

extern "C" PACKING_EXPORT double packing_pocket_energy(
    const double* pose, const double* sizes, int n, double box, double clearance,
    const double* walls, int count, double* gradient, double* size_gradient, double* worst) {
    return pocket_energy(pose,sizes,n,box,clearance,walls,count,gradient,size_gradient,worst,nullptr);
}

extern "C" PACKING_EXPORT double packing_pocket_gradient(
    const double* pose, const double* sizes, int n, double box, double clearance,
    const double* walls, int count, double* gradient, double* size_gradient, double* worst,
    double* wall_gradient) {
    return pocket_energy(pose,sizes,n,box,clearance,walls,count,gradient,size_gradient,worst,wall_gradient);
}
