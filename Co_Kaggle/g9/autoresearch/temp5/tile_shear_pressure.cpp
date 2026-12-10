// Separating-axis pressure for temporary area-preserving tile shears.
#include "../common/cpp/pressure.cpp"

namespace {
struct Vector {
    double x,y;
    Vector operator+(Vector r) const { return {x+r.x,y+r.y}; }
    Vector operator-(Vector r) const { return {x-r.x,y-r.y}; }
    Vector operator*(double k) const { return {x*k,y*k}; }
    Vector turn() const { return {-y,x}; }
    double dot(Vector r) const { return x*r.x+y*r.y; }
};

struct TileAxes {
    Vector side_a,side_b;
    Vector normals[2];
    double gamma, side;
};

struct Support {
    Vector point;
    double length, shear_rate;
};

thread_local std::vector<TileAxes> shape;

Support support(const TileAxes& tile, Vector normal) {
    const double a=normal.dot(tile.side_a), b=normal.dot(tile.side_b);
    const double sa=(a>0.)-(a<0.), sb=(b>0.)-(b<0.);
    return {(tile.side_a*sa+tile.side_b*sb)*.5,(std::abs(a)+std::abs(b))*.5,.5*sb*a};
}

}  // namespace

extern "C" PACKING_EXPORT double packing_tile_shears(
    const double* pose, const double* sizes, const double* shears, int n, double box, double gap,
    double* gradient, double* max_violation) {
    double pitch=cell_width;
    for (int i=0;i<n;++i) {
        pitch=std::max(pitch,sizes[i]*std::hypot(1.+std::abs(shears[i]),1.)+gap+1e-10);
    }
    const int count=int(box/pitch)+2;
    auto& head=workspace.head;
    auto& next=workspace.next;
    head.assign(count*count,-1);
    next.resize(n);
    shape.resize(n);
    std::fill(gradient,gradient+4*n,0.);
    double loss=0.,worst=0.;
    const auto weight = [&](double penetration) {
        if (penetration<=0.) return 0.;
        loss+=penetration*penetration;
        worst=std::max(worst,penetration);
        return 2.*penetration;
    };
    const auto cell = [&](double value) { return std::clamp(int(std::floor(value/pitch)),0,count-1); };
    for (int i=0;i<n;++i) {
        const auto* tile=pose+3*i;
        const double side=sizes[i], gamma=shears[i], inv=1./std::hypot(1.,gamma);
        const Vector forward{std::cos(tile[2]),std::sin(tile[2])};
        const Vector across=forward.turn();
        shape[i]={forward*side,(across+forward*gamma)*side,{across,(forward-across*gamma)*inv},gamma,side};
        const auto& a=shape[i];
        for (int k=0;k<2;++k) {
            const Vector normal=k ? Vector{0.,1.} : Vector{1.,0.};
            const auto h=support(a,normal);
            const double lower=weight(h.length-tile[k]);
            const double upper=weight(h.length+tile[k]-box);
            gradient[3*i+k]+=upper-lower;
            gradient[3*i+2]+=(upper+lower)*normal.dot(h.point.turn());
            gradient[3*n+i]+=(upper+lower)*h.shear_rate;
        }
        const int col=cell(tile[0]),row=cell(tile[1]);
        for (int r=std::max(0,row-1);r<=std::min(count-1,row+1);++r) {
            for (int c=std::max(0,col-1);c<=std::min(count-1,col+1);++c) {
                for (int j=head[r*count+c];j>=0;j=next[j]) {
                    const Vector delta{pose[3*j]-tile[0],pose[3*j+1]-tile[1]};
                    if (std::max(std::abs(delta.x),std::abs(delta.y))>=pitch) continue;
                    const auto& b=shape[j];
                    const TileAxes* layouts[2]={&a,&b};
                    int best=0;
                    double smallest=1e10;
                    for (int axis=0;axis<4;++axis) {
                        const auto& own=*layouts[axis/2];
                        const auto& other=*layouts[1-axis/2];
                        const Vector normal=own.normals[axis%2];
                        const double h=axis%2 ? own.side/(2.*std::hypot(1.,own.gamma)) : own.side/2.;
                        const double penetration=h+support(other,normal).length-std::abs(normal.dot(delta))+gap;
                        if (penetration<smallest) { best=axis;smallest=penetration; }
                    }
                    const double force=weight(smallest);
                    if (force==0.) continue;
                    const int owner=best<2 ? i : j, neighbor=best<2 ? j : i;
                    const auto& own=shape[owner];
                    const Vector normal=own.normals[best%2];
                    const auto h=support(shape[neighbor],normal);
                    const double sign=std::copysign(1.,normal.dot(delta));
                    const double swing=normal.turn().dot(h.point-delta*sign);
                    const double turn_slant=best%2 ? -1./(1.+own.gamma*own.gamma) : 0.;
                    const double width_slant=best%2 ? own.side*.5*own.gamma*turn_slant/std::hypot(1.,own.gamma) : 0.;
                    gradient[3*i]+=force*normal.x*sign;
                    gradient[3*j]-=force*normal.x*sign;
                    gradient[3*i+1]+=force*normal.y*sign;
                    gradient[3*j+1]-=force*normal.y*sign;
                    gradient[3*owner+2]+=force*swing;
                    gradient[3*neighbor+2]+=force*normal.dot(h.point.turn());
                    gradient[3*n+owner]+=force*(width_slant+swing*turn_slant);
                    gradient[3*n+neighbor]+=force*h.shear_rate;
                }
            }
        }
        const int address=row*count+col;
        next[i]=head[address];
        head[address]=i;
    }
    *max_violation=worst;
    return loss;
}
