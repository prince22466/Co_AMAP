// Overlap pressure and side-length derivatives for uniformly scaled squares.
#include "../common/cpp/pressure.cpp"

static double size_energy(
    const double* pose, const double* sizes, int n, double box, double clearance,
    double* gradient, double* size_gradient, double* max_violation, bool walls) {
    const double largest = *std::max_element(sizes, sizes+n);
    const double pitch = std::max(cell_width,std::sqrt(2.)*largest+clearance+1e-10);
    const int count = int(box/pitch)+2;
    auto& [axes,heads,links] = workspace;
    axes.resize(n);
    heads.assign(count*count,-1);
    links.resize(n);
    std::fill(gradient,gradient+3*n,0.);
    std::fill(size_gradient,size_gradient+n,0.);
    const auto index = [&](double x) { return std::clamp(int(std::floor(x/pitch)),0,count-1); };
    double energy=0., worst=0.;
    for (int i=0;i<n;++i) {
        const auto* tile=pose+3*i;
        const double a=tile[2], c=std::cos(a), s=std::sin(a), size=sizes[i];
        axes[i]={c,s};
        const double extent=(std::abs(c)+std::abs(s))*.5;
        const double derivative=(-std::copysign(1.,c)*s+std::copysign(1.,s)*c)*.5;
        if (walls) for (int axis : {0,1}) for (double sign : {-1.,1.}) {
            const double overlap=size*extent+sign*(tile[axis]-box*.5)-box*.5;
            if (overlap<=0.) continue;
            const double weight=2.*overlap;
            energy+=overlap*overlap;
            worst=std::max(worst,overlap);
            gradient[3*i+axis]+=weight*sign;
            gradient[3*i+2]+=weight*size*derivative;
            size_gradient[i]+=weight*extent;
        }
        const int col=index(tile[0]), row=index(tile[1]);
        for (int r=std::max(0,row-1);r<=std::min(count-1,row+1);++r) {
            for (int k=std::max(0,col-1);k<=std::min(count-1,col+1);++k) {
                for (int j=heads[r*count+k];j>=0;j=links[j]) {
                    const double dx=pose[3*j]-tile[0], dy=pose[3*j+1]-tile[1], other=sizes[j];
                    if (std::max(std::abs(dx),std::abs(dy))>=pitch) continue;
                    const auto [cj,sj]=axes[j];
                    const double cos_rel=cj*c+sj*s, sin_rel=sj*c-cj*s;
                    const double projection_extent=(std::abs(cos_rel)+std::abs(sin_rel))*.5;
                    const double extent_rate=(-std::copysign(1.,cos_rel)*sin_rel+
                                              std::copysign(1.,sin_rel)*cos_rel)*.5;
                    const double support[2]={size*.5+other*projection_extent,other*.5+size*projection_extent};
                    const double ux[4]={c,-s,cj,-sj}, uy[4]={s,c,sj,cj};
                    int face=0;
                    double dot=ux[0]*dx+uy[0]*dy;
                    double overlap=support[0]-std::abs(dot)+clearance;
                    for (int k2=1;k2<4;++k2) {
                        const double projection=ux[k2]*dx+uy[k2]*dy;
                        const double deficit=support[k2/2]-std::abs(projection)+clearance;
                        if (deficit<overlap) { face=k2; overlap=deficit; dot=projection; }
                    }
                    if (overlap<=0.) continue;
                    const bool first=face<2;
                    const double sign=std::copysign(1.,dot), vx=sign*ux[face], vy=sign*uy[face];
                    const double turn=-vy*dx+vx*dy;
                    const double turn_support=extent_rate*(first ? other : size);
                    const double weight=2.*overlap;
                    gradient[3*i]+=weight*vx;
                    gradient[3*j]-=weight*vx;
                    gradient[3*i+1]+=weight*vy;
                    gradient[3*j+1]-=weight*vy;
                    gradient[3*i+2]+=weight*(-turn_support-(first ? turn : 0.));
                    gradient[3*j+2]+=weight*(turn_support-(first ? 0. : turn));
                    size_gradient[i]+=weight*(first ? .5 : projection_extent);
                    size_gradient[j]+=weight*(first ? projection_extent : .5);
                    energy+=overlap*overlap;
                    worst=std::max(worst,overlap);
                }
            }
        }
        const int cell=row*count+col;
        links[i]=heads[cell];
        heads[cell]=i;
    }
    *max_violation=worst;
    return energy;
}

extern "C" PACKING_EXPORT double packing_size_energy(
    const double* pose, const double* sizes, int n, double box, double clearance,
    double* gradient, double* size_gradient, double* max_violation) {
    return size_energy(pose,sizes,n,box,clearance,gradient,size_gradient,max_violation,true);
}
