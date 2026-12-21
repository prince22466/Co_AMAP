// Chemistry-only SOS block rotations. Rotate each group's columns together
// with its identity offsets to reduce the LCU 1-norm without changing H.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numbers>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using Vec = std::vector<double>;
struct Event {double angle; int row, column; int next_sign;};
constexpr double pi = std::numbers::pi_v<double>;
constexpr double left = -pi/4, right = pi/4;

double sign(double a) { return a > 0 ? 1 : (a < 0 ? -1 : 0); }

double best_angle(const Vec& x, const Vec& y, std::vector<Event>& es) {
    double xnorm=0, ynorm=0;
    for (size_t i=0;i<x.size();++i) { xnorm+=std::abs(x[i]); ynorm+=std::abs(y[i]); }
    double best=xnorm*xnorm+ynorm*ynorm, angle=0;
    double A=0,B=0,C=0,D=0;
    es.clear();
    auto wrap=[](double t){ return std::remainder(t,pi); };
    for (size_t i=0;i<x.size();++i) {
        double a=x[i], b=y[i];
        if (a == 0 && b == 0) continue;
        double tx=wrap(std::atan2(-a,b)), ty=wrap(std::atan2(b,a));
        double sx = std::abs(tx-left)<1e-14 ? sign(a+b) : sign(a-b);
        double sy = std::abs(ty-left)<1e-14 ? sign(b-a) : sign(b+a);
        A+=sx*a; B+=sx*b; C+=sy*b; D-=sy*a;
        if (tx>left+1e-14 && tx<right)
            es.push_back({tx, static_cast<int>(i), 0,
                         static_cast<int>(sign(-a*std::sin(tx)+b*std::cos(tx)))});
        if (ty>left+1e-14 && ty<right)
            es.push_back({ty, static_cast<int>(i), 1,
                         static_cast<int>(sign(-a*std::cos(ty)-b*std::sin(ty)))});
    }
    std::sort(es.begin(),es.end(),[](auto a,auto b){return a.angle<b.angle;});
    auto test=[&](double t) {
        double c=std::cos(t),s=std::sin(t);
        double a=A*c+B*s,b=C*c+D*s;
        double f=a*a+b*b;
        if(f+1e-13<best) { best=f; angle=t; }
    };
    auto segment=[&](double lo,double hi) {
        test(lo);
        const double k00=A*A+C*C,k11=B*B+D*D,k01=A*B+C*D;
        double t=std::remainder(0.5*(std::atan2(2*k01,k00-k11)+pi),pi);
        if(t>lo && t<hi) test(t);
    };
    double previous=left;
    for(auto e:es) {
        segment(previous,e.angle);
        double a=x[e.row],b=y[e.row],z=2.0*e.next_sign;
        if (e.column==0) {A+=z*a; B+=z*b;}
        else {C+=z*b; D-=z*a;}
        previous=e.angle;
    }
    segment(previous,right);test(right);
    return angle;
}

int main(int argc,char**argv){
    if(argc!=7) {std::cerr<<"usage: rotate_offsets IN RAW_OUT R BplusOne C SWEEPS\n";return 2;}
    const size_t R=std::stoul(argv[3]), B=std::stoul(argv[4]), C=std::stoul(argv[5]);
    const unsigned sweeps=std::stoul(argv[6]);
    Vec data(R*B*C);
    std::ifstream in(argv[1],std::ios::binary);
    if(!in.read(reinterpret_cast<char*>(data.data()), data.size()*sizeof(double))) return 3;
    Vec x(B),y(B);
    std::vector<Event> ev;
    ev.reserve(2*B);
    std::vector<std::pair<size_t,size_t>> pairs;
    for(size_t i=0;i<C;++i)for(size_t j=i+1;j<C;++j)pairs.emplace_back(i,j);
    std::mt19937 rng(9171);
    for(size_t r=0;r<R;++r) {
        double* w=data.data()+r*B*C;
        for(unsigned s=0;s<sweeps;++s) {
            std::shuffle(pairs.begin(),pairs.end(),rng);
            double gains=0;
            for(auto [i,j]:pairs) {
                double oldx=0,oldy=0;
                for(size_t k=0;k<B;++k) {x[k]=w[k*C+i];y[k]=w[k*C+j];oldx+=std::abs(x[k]);oldy+=std::abs(y[k]);}
                double theta=best_angle(x,y,ev), cs=std::cos(theta),sn=std::sin(theta);
                if(theta==0)continue;
                double nx=0,ny=0;
                for(size_t k=0;k<B;++k){nx+=std::abs(cs*x[k]+sn*y[k]);ny+=std::abs(cs*y[k]-sn*x[k]);}
                double gain=oldx*oldx+oldy*oldy-nx*nx-ny*ny;
                if(gain<1e-12)continue; // actual reduction check, independent of signed sums
                gains+=gain;
                for(size_t k=0;k<B;++k){w[k*C+i]=cs*x[k]+sn*y[k];w[k*C+j]=cs*y[k]-sn*x[k];}
            }
            if(gains<1e-10) break;
        }
    }
    std::ofstream out(argv[2],std::ios::binary);
    if(!out.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(double)))return 4;
}
