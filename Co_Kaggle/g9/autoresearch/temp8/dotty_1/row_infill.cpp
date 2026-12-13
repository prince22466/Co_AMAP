#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <vector>
using namespace std;
struct P { double x,y,a; };
struct Q { double x,y,a,c,s,d; };
struct Box { double w,h; vector<Q> q; };
constexpr double eps=2e-8, pitch=1+eps;

Box box(const vector<P>& ps,double ang) {
    double c=cos(ang),s=sin(ang),l=1e9,b=1e9,r=-1e9,t=-1e9;
    Box out{};
    for(auto p:ps) {
        double x=pitch*(c*p.x-s*p.y), y=pitch*(s*p.x+c*p.y);
        double a=p.a+ang, C=cos(a), S=sin(a), hw=(abs(C)+abs(S))/2;
        l=min(l,x-hw); b=min(b,y-hw); r=max(r,x+hw); t=max(t,y+hw);
        out.q.push_back({x,y,a,C,S,hw+0.5+eps});
    }
    out.w=r-l+2*eps; out.h=t-b+2*eps;
    for(auto& q:out.q) { q.x+=eps-l; q.y+=eps-b; }
    return out;
}

bool clip(double mul,double bias,double d,double& l,double& r) {
    if(abs(mul)<1e-14) return abs(bias)<d;
    double a=(-d-bias)/mul,b=(d-bias)/mul;
    l=max(l,min(a,b)); r=min(r,max(a,b));
    return l<r;
}

vector<P> pack(const Box& core,double L,double tx,double ty,double off,double upper) {
    vector<P> ps;
    vector<pair<double,double>> blocked;
    blocked.reserve(core.q.size());
    for (double y=.5+eps+off; y<=L-.5-eps; y+=pitch) {
        blocked.clear();
        // Keep only rows near the core; in free rows the loop is empty.
        if (y>=ty-0.5-eps && y<=ty+core.h+0.5+eps) for(const auto& q:core.q) {
            double dy=y-(q.y+ty), cx=q.x+tx;
            if(abs(dy)>=q.d) continue;
            double l=-q.d,r=q.d;
            if(clip(q.c,q.s*dy,q.d,l,r) && clip(-q.s,q.c*dy,q.d,l,r))
                blocked.emplace_back(l+cx,r+cx);
        }
        sort(blocked.begin(),blocked.end());
        double x=.5+eps;
        for(auto [l,r]:blocked) {
            while(x<l && x<=upper) { ps.push_back({x,y,0.}); x+=pitch; }
            if(x<r) x=r;
        }
        while(x<=upper) { ps.push_back({x,y,0.}); x+=pitch; }
    }
    for(const auto& q:core.q) ps.push_back({q.x+tx,q.y+ty,q.a});
    return ps;
}

int main() {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    vector<double> incumbent(1001);
    for(int n=1;n<=1000;++n) cin>>incumbent[n];
    int count,focus; double target; cin>>count>>focus>>target;
    vector<Box> seeds;
    const double pi=acos(-1);
    for(int k=0;k<count;++k) {
        int n; cin>>n;
        vector<P> ps(n);
        for(auto& p:ps) cin>>p.x>>p.y>>p.a;
        for(int i=0;i<8;++i) seeds.push_back(box(ps,pi*i/28));
    }
    map<int,vector<P>> offers;
    long long trials=0;
    vector<double> sides;
    if(focus) sides.push_back(target);
    else for(int m=2;m<32;++m) for(double frac:{.25,.4,.55,.68,.78,.86,.92,.97,.995}) sides.push_back(m+frac);
    int best_count=0;
    for(double L:sides) {
        int m=int(L); double frac=L-m;
        for(const auto& c:seeds) {
            if(c.w>L || c.h>L) continue;
            double roomX=L-c.w,roomY=L-c.h;
            array<double,5> xs{0.,min(.31,roomX),roomX*.5,max(0.,roomX-.31),roomX};
            array<double,5> ys{0.,min(.31,roomY),roomY*.5,max(0.,roomY-.31),roomY};
            for(double x:xs) for(double y:ys) for(double off:{0.,frac*.5,frac*.999}) {
                auto p=pack(c,L,x,y,off,L-.5-eps);
                ++trials;
                best_count=max<int>(best_count,p.size());
                if (focus && focus>(int)p.size()) continue;
                int cap=min<int>(1000,p.size());
                // Bounding-box calculation uses the exact emitted pose order.
                double l=1e9,r=-1e9,b=1e9,t=-1e9;
                // Keep all core tiles while removing fill cells if needed.
                rotate(p.begin(),p.end()-c.q.size(),p.end());
                for(int j=0;j<cap;++j) {
                    auto z=p[j]; double w=(abs(cos(z.a))+abs(sin(z.a)))*.5;
                    l=min(l,z.x-w); r=max(r,z.x+w); b=min(b,z.y-w); t=max(t,z.y+w);
                    int n=j+1;
                    if(n<(int)c.q.size() || n<m*m+1 || (focus && n!=focus)) continue;
                    double side=max(r-l,t-b);
                    if(side<incumbent[n]-1e-7) {
                       incumbent[n]=side;
                       offers[n]=vector<P>(p.begin(),p.begin()+n);
                    }
                }
            }
        }
        if(frac==.995) cerr<<"through side "<<m+1<<": "<<trials<<" placements, "<<offers.size()<<" offers\n";
    }
    cerr<<"trials "<<trials<<"; maximum generated tile count "<<best_count<<"; offers "<<offers.size()<<'\n';
    cout<<setprecision(17);
    for(auto& [n,ps]:offers) for(int j=0;j<n;++j) {
        const auto p=ps[j];
        cout<<n*(n-1)/2+j<<','<<n<<','<<j<<','<<p.x<<','<<p.y<<','<<p.a<<'\n';
    }
    return 0;
}
