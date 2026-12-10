// Use the shared overlap kernel with parallelogram wall normals.
#include "size_pressure.cpp"

namespace {
thread_local std::vector<double> padded, size_gradient;
}

extern "C" PACKING_EXPORT double packing_shear_energy(
    const double* pose, const double* sizes, int n, double box, double shear_x, double shear_y,
    double clearance, double* gradient, double* max_violation) {
    size_gradient.resize(n);
    if (shear_x==0. && shear_y==0.) {
        return packing_size_energy(pose,sizes,n,box,clearance,gradient,size_gradient.data(),max_violation);
    }

    // The padding leaves only pair forces active in the shared kernel.
    double low_x=0., low_y=0., high_x=box, high_y=box;
    for (int i=0;i<n;++i) {
        low_x=std::min(low_x,pose[3*i]);
        low_y=std::min(low_y,pose[3*i+1]);
        high_x=std::max(high_x,pose[3*i]);
        high_y=std::max(high_y,pose[3*i+1]);
    }
    const double pad=1.+*std::max_element(sizes,sizes+n);
    padded.resize(3*n);
    for (int i=0;i<n;++i) {
        padded[3*i]=pose[3*i]-low_x+pad;
        padded[3*i+1]=pose[3*i+1]-low_y+pad;
        padded[3*i+2]=pose[3*i+2];
    }
    double value=packing_size_energy(padded.data(),sizes,n,std::max(high_x-low_x,high_y-low_y)+2*pad,
                                     clearance,gradient,size_gradient.data(),max_violation);
    // These are the rows of the inverse of Sx(shear_x) Sy(shear_y).
    const double x[2]={1.,-shear_y}, y[2]={-shear_x,1.+shear_x*shear_y};
    for (int axis=0;axis<2;++axis) {
        const double inv=1./std::hypot(x[axis],y[axis]);
        const double u=x[axis]*inv,v=y[axis]*inv, half=box*inv/2.;
        for (int i=0;i<n;++i) {
            const auto* tile=pose+3*i;
            const auto [c,s]=workspace.axes[i];
            const double normal=u*c+v*s, tangent=-u*s+v*c;
            const double extent=(std::abs(normal)+std::abs(tangent))*sizes[i]/2.;
            const double projection=u*(tile[0]-box/2.)+v*(tile[1]-box/2.);
            for (double sign : {-1.,1.}) {
                const double overlap=extent+sign*projection-half;
                if (overlap<=0.) continue;
                const double weight=2.*overlap;
                value+=overlap*overlap;
                *max_violation=std::max(*max_violation,overlap);
                gradient[3*i]+=weight*sign*u;
                gradient[3*i+1]+=weight*sign*v;
                gradient[3*i+2]+=weight*sizes[i]/2.*(std::copysign(1.,normal)*tangent-
                                                       std::copysign(1.,tangent)*normal);
            }
        }
    }
    return value;
}
