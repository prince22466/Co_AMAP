// Pair forces with a temporary interaction across either pair of box edges.
#include "size_pressure.cpp"

namespace {
thread_local std::vector<double> wrapped;
}

extern "C" PACKING_EXPORT double packing_periodic_energy(
    const double* pose, const double* sizes, int n, double box, double clearance,
    const double* wall, const double* image, double* gradient, double* max_violation) {
    const double span=std::sqrt(2.)*(*std::max_element(sizes,sizes+n))+clearance+1e-10;
    const int count=std::max(1,int(box/std::max(span,cell_width)));
    const double pitch=box/count;
    auto& [axes,head,next] = workspace;
    axes.resize(n);
    head.assign(count*count,-1);
    next.resize(n);
    wrapped.resize(n*2);
    std::fill(gradient,gradient+3*n,0.);
    double loss=0.,worst=0.;
    const auto weight = [&](double penetration,double factor) {
        if (penetration<=0. || factor<=0.) return 0.;
        loss+=factor*penetration*penetration;
        worst=std::max(worst,penetration);
        return 2.*factor*penetration;
    };
    const auto cell = [&](double value) { return std::clamp(int(value/pitch),0,count-1); };
    const auto in_box = [&](double v) { return v-box*std::floor(v/box); };
    // Enumerate each neighboring cell once even for the smallest test boxes.
    const int stop=count==1 ? -1 : (count==2 ? 0 : 1);
    for (int i=0;i<n;++i) {
        const auto* tile=pose+3*i;
        const double x=in_box(tile[0]),y=in_box(tile[1]);
        const double c=std::cos(tile[2]),s=std::sin(tile[2]),size=sizes[i];
        axes[i]={c,s};
        wrapped[2*i]=x;
        wrapped[2*i+1]=y;
        const double h=(std::abs(c)+std::abs(s))*size/2.;
        const double dh=(-std::copysign(1.,c)*s+std::copysign(1.,s)*c)*size/2.;
        for (int axis=0;axis<2;++axis) {
            const double p=wrapped[2*i+axis];
            const double lower=weight(h-p,wall[axis]), upper=weight(h+p-box,wall[axis]);
            gradient[3*i+axis]+=upper-lower;
            gradient[3*i+2]+=(upper+lower)*dh;
        }
        const int col=cell(x),row=cell(y);
        for (int r=-1;r<=stop;++r) for (int k=-1;k<=stop;++k) {
            const int near=((row+r+count)%count)*count+(col+k+count)%count;
            for (int j=head[near];j>=0;j=next[j]) {
                double dx=wrapped[2*j]-x,dy=wrapped[2*j+1]-y,factor=1.;
                if (std::abs(dx)>box/2.) { dx-=std::copysign(box,dx);factor*=image[0]; }
                if (std::abs(dy)>box/2.) { dy-=std::copysign(box,dy);factor*=image[1]; }
                if (factor<=0. || std::max(std::abs(dx),std::abs(dy))>=span) continue;
                const auto [cj,sj]=axes[j];
                const double cosine=cj*c+sj*s,sine=sj*c-cj*s,other=sizes[j];
                const double length=(std::abs(cosine)+std::abs(sine))*.5;
                const double supports[2]={size*.5+other*length,other*.5+size*length};
                const double u[4]={c,-s,cj,-sj},v[4]={s,c,sj,cj};
                int best=0;
                double projection=c*dx+s*dy,overlap=supports[0]-std::abs(projection)+clearance;
                for (int a=1;a<4;++a) {
                    const double dot=u[a]*dx+v[a]*dy;
                    const double penetration=supports[a/2]-std::abs(dot)+clearance;
                    if (penetration<overlap) { best=a;overlap=penetration;projection=dot; }
                }
                const double force=weight(overlap,factor);
                if (force<=0.) continue;
                const double sign=std::copysign(1.,projection), ux=u[best]*sign,uy=v[best]*sign;
                const double swing=-uy*dx+ux*dy;
                const double change=(-std::copysign(1.,cosine)*sine+std::copysign(1.,sine)*cosine)*
                                    (best<2 ? other : size)/2.;
                gradient[3*i]+=force*ux;
                gradient[3*j]-=force*ux;
                gradient[3*i+1]+=force*uy;
                gradient[3*j+1]-=force*uy;
                gradient[3*i+2]-=force*(change+(best<2 ? swing : 0.));
                gradient[3*j+2]+=force*(change-(best>=2 ? swing : 0.));
            }
        }
        const int address=row*count+col;
        next[i]=head[address];
        head[address]=i;
    }
    *max_violation=worst;
    return loss;
}
