// Reduce the penalty on selected boundary contacts during temporary rigid fits.
#include "../common/cpp/pressure.cpp"

extern "C" PACKING_EXPORT double packing_seam_energy(
    const double* pose, int n, double box, double clearance, const int* pairs,
    const double* allowances, int count, double* gradient, double* worst) {
    double energy = packing_energy(pose,n,box,clearance,gradient,worst);
    for (int pair=0; pair<count; ++pair) {
        // The shared kernel visits each pair from its higher-indexed tile.
        const int j=pairs[2*pair], i=pairs[2*pair+1];
        const double* tile=pose+3*i;
        const double* other=pose+3*j;
        const double dx=other[0]-tile[0], dy=other[1]-tile[1];
        if (std::max(std::abs(dx),std::abs(dy))>=cell_width) {
            continue;
        }
        const auto [c,s]=workspace.axes[i];
        const auto [cj,sj]=workspace.axes[j];
        const double cosine=cj*c+sj*s, sine=sj*c-cj*s;
        const double support=(1.+std::abs(cosine)+std::abs(sine))*.5;
        const double vx[4]={c,-s,cj,-sj};
        const double vy[4]={s,c,sj,cj};
        double projection=vx[0]*dx+vy[0]*dy;
        int face=0;
        for (int axis=1; axis<4; ++axis) {
            const double trial=vx[axis]*dx+vy[axis]*dy;
            if (std::abs(trial)>std::abs(projection)) {
                projection=trial;
                face=axis;
            }
        }
        const double gap=support+clearance-std::abs(projection);
        if (gap<=0.) {
            continue;
        }
        const double concession=std::min(gap,allowances[pair]);
        const double weight=-2.*concession;
        const double sign=std::copysign(1.,projection);
        const double x=sign*vx[face], y=sign*vy[face];
        const double rotation=-y*dx+x*dy;
        const double support_rate=(-std::copysign(1.,cosine)*sine+std::copysign(1.,sine)*cosine)*.5;
        gradient[3*i]+=weight*x;
        gradient[3*j]-=weight*x;
        gradient[3*i+1]+=weight*y;
        gradient[3*j+1]-=weight*y;
        gradient[3*i+2]+=weight*(-support_rate-(face<2 ? rotation : 0.));
        gradient[3*j+2]+=weight*(support_rate-(face>=2 ? rotation : 0.));
        energy+=concession*(concession-2.*gap);
    }
    return std::max(0.,energy);
}
