// Build from the same decimal-text seed stream as row_infill.cpp.
#define main archived_one_phase_main
#include "row_infill.cpp"
#undef main

using Interval = pair<double,double>;
using BlockRows = vector<pair<double,vector<Interval>>>;

BlockRows rows(const Box& core,double L,double tx,double ty,double phase) {
    BlockRows result;
    for(double y=.5+eps+phase;y<=L-.5-eps;y+=pitch) {
        vector<Interval> iv;
        for(const auto& q:core.q) {
            double dy=y-(q.y+ty), cx=q.x+tx;
            if(abs(dy)>=q.d) continue;
            double l=-q.d,r=q.d;
            if(clip(q.c,q.s*dy,q.d,l,r) && clip(-q.s,q.c*dy,q.d,l,r)) iv.emplace_back(l+cx,r+cx);
        }
        sort(iv.begin(),iv.end());
        vector<Interval> merged;
        for(auto [l,r]:iv) {
            if(!merged.empty() && l<=merged.back().second)
                merged.back().second=max(merged.back().second,r);
            else merged.emplace_back(l,r);
        }
        result.emplace_back(y,move(merged));
    }
    return result;
}

int fill(const BlockRows& rs,double left,double right,vector<P>* points=nullptr) {
    int count=0;
    for(const auto& [y,blocked]:rs) {
        double x=left+.5+eps, upper=right-.5-eps;
        if(x>upper) break;
        // Bound by the (closed) placed band and the (open) forbidden interval.
        auto take=[&](double l) {
            double top=min(upper,nextafter(l,-numeric_limits<double>::infinity()));
            if(x>top) return;
            int k=1+int(floor((top-x)/pitch));
            if(points) for(int j=0;j<k;++j) points->push_back({x+j*pitch,y,0.});
            count+=k;
            x+=k*pitch;
        };
        for(auto [l,r]:blocked) {
            if(x>upper) break;
            if(r<=x) continue;
            take(l);
            x=max(x,r);
        }
        take(numeric_limits<double>::infinity());
    }
    return count;
}

int main() {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    vector<double> incumbent(1001);
    for(int n=1;n<=1000;++n) cin>>incumbent[n];
    int count,n; double L; cin>>count>>n>>L;
    if(!cin || n<1 || n>1000 || L<2 || L>32) return 2;
    int unified=-1,split=-1;
    long long trials=0, intervals=0;
    double best_side=incumbent[n];
    vector<P> best;
    const double pi=acos(-1);
    for(int k=0;k<count;++k) {
        int size; cin>>size;
        vector<P> donor(size);
        for(auto& p:donor) cin>>p.x>>p.y>>p.a;
        for(double delta:{-.02,-.005,0.,.005,.02}) for(int axis=0;axis<2;++axis) {
            auto core=box(donor,axis*pi/2+delta);
            if(core.w>L || core.h>L) continue;
            const double W=L-core.w,H=L-core.h;
            for(double fx:{0.,.25,.5,.75,1.}) for(double fy:{0.,.25,.5,.75,1.}) {
                double tx=W*fx,ty=H*fy;
                ++trials;
                vector<BlockRows> versions;
                vector<double> phases{0.,.03,.08,.15,.25,.35,.45,.55,.65,.75,.9,(L-floor(L))/2};
                for(double phase:phases) versions.push_back(rows(core,L,tx,ty,phase));
                vector<double> cuts{0.,L};
                double remainder=L-floor(L);
                for(int i=1;i<=9;++i) {
                    double p=i*L/10;
                    for(double xx:{floor(p)+.01,floor(p)+remainder*.5,floor(p)+remainder*.95})
                        if(xx>1. && xx<L-1.) cuts.push_back(xx);
                }
                sort(cuts.begin(),cuts.end());
                cuts.erase(unique(cuts.begin(),cuts.end()),cuts.end());
                const int N=cuts.size();
                vector<vector<int>> caps(N,vector<int>(N,-1)), idx=caps;
                for(int a=0;a<N-1;++a) for(int b=a+1;b<N;++b) {
                    if(cuts[b]-cuts[a]<1+2*eps) continue;
                    ++intervals;
                    for(int i=0;i<(int)versions.size();++i) {
                        int c=fill(versions[i],cuts[a],cuts[b]);
                        if(c>caps[a][b]) caps[a][b]=c,idx[a][b]=i;
                    }
                }
                unified=max(unified,size+caps[0][N-1]);
                // A vertical split separates the occupied squares of neighboring bands.
                vector<vector<int>> dp(4,vector<int>(N,-100000)), prev(4,vector<int>(N,-1));
                dp[0][0]=0;
                for(int j=1;j<=3;++j) for(int b=1;b<N;++b) for(int a=0;a<b;++a)
                    if(caps[a][b]>=0 && dp[j-1][a]+caps[a][b]>dp[j][b]) {
                        dp[j][b]=dp[j-1][a]+caps[a][b]; prev[j][b]=a;
                    }
                split=max(split,size+max(dp[2][N-1],dp[3][N-1]));
                for(int j=1;j<=3;++j) {
                    if(size+dp[j][N-1]<n) continue;
                    vector<P> ps;
                    for(auto q:core.q) ps.push_back({q.x+tx,q.y+ty,q.a});
                    int b=N-1;
                    for(int a,jj=j;jj>0;--jj,b=a) {
                        a=prev[jj][b];
                        if(a<0) return 3;
                        fill(versions[idx[a][b]],cuts[a],cuts[b],&ps);
                    }
                    if((int)ps.size()<n) return 4;
                    ps.resize(n);
                    double l=1e9,r=-1e9,bot=1e9,top=-1e9;
                    for(auto p:ps) {
                        double h=(abs(cos(p.a))+abs(sin(p.a)))/2;
                        l=min(l,p.x-h); r=max(r,p.x+h); bot=min(bot,p.y-h); top=max(top,p.y+h);
                    }
                    double side=max(r-l,top-bot);
                    if(side<best_side-1e-7) best_side=side,best=move(ps);
                }
            }
        }
    }
    cerr<<"donor placements "<<trials<<"; band intervals "<<intervals
        <<"; best one phase "<<unified<<"; best 2-3 bands "<<split
        <<"; offers "<<!best.empty()<<'\n';
    cout<<setprecision(17);
    for(int j=0;j<(int)best.size();++j) {
        auto p=best[j];
        cout<<n*(n-1)/2+j<<','<<n<<','<<j<<','<<p.x<<','<<p.y<<','<<p.a<<'\n';
    }
}
