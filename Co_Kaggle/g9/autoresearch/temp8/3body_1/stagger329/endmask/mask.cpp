#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <utility>
#include <vector>
#include <ctime>
using namespace std;
using Z=int64_t;
struct P { Z x,y; };
struct H { P m,u; int hold; };
Z sq(Z x){return x*x;}
Z px(P a,P b){return abs(a.x*b.x+a.y*b.y);}
Z py(P a,P b){return abs(a.y*b.x-a.x*b.y);}
Z proj(P a,P b){return max(px(a,b),py(a,b));}
constexpr Z D=1<<23,B=D/512, G=2*B;
constexpr int L=125,U=4636,N=U-L+1;
static_assert(L*1000 <= 489*256 && (U+1)*1000 >=18111*256);
constexpr Z eps=B*1415/1000+17;
constexpr int R=106, M=2*R+1;
static_assert((512+2*R+1)*(512+2*R+1)>2*512*512);
P ctr(int i,int j){return {i*G+B,j*G+B};}
H h[328];
Z gate[328][M];
P ax[M];
unsigned char mask[N*N];
int pos(int i,int j){return (i-L)*N+(j-L);}
Z divnear(Z x,Z y) {return (x<0 ? -1:1)*((abs(x)+y/2)/y);}
bool clear(P t,const vector<int>& nearby) {
    for(int z=0;z<M;++z) {
        bool ok=true;
        for(int p:nearby){
            auto a=h[p];
            P d={t.x-a.m.x,t.y-a.m.y};
            if(max(proj(a.u,d),proj(ax[z],d))<gate[p][z]){ok=false;break;}
        }
        if(ok)return true;
    }
    return false;
}
int main(){
    for(int z=0;z<M;z++) {
        Z j=z-R, v=256*256+j*j;
        ax[z]={divnear((256*256-j*j)*D,v),divnear(512*j*D,v)};
    }
    for(int p=0;p<328;p++){
        H a;
        cin>>a.m.x>>a.m.y>>a.u.x>>a.u.y>>a.hold;
        assert(cin && a.m.x>0 && a.m.y>0 && a.m.x<19*D && a.m.y<19*D);
        assert(abs(a.u.x)<=D && abs(a.u.y)<=D);
        h[p]=a;
        for (int z=0;z<M;z++){
            Z small=(px(a.u,ax[z])+py(a.u,ax[z]))/D-12;
            gate[p][z]=D*((D+small*256/257)/2-eps);
        }
        // Every frozen host is active in the baseline mask.
        int x=a.m.x/G,y=a.m.y/G;
        for(int i=max(L,x-315);i<=min(U,x+315);i++)
            for(int j=max(L,y-315);j<=min(U,y+315);j++) {
                P t=ctr(i,j),d={t.x-a.m.x,t.y-a.m.y};
                Z e=max<Z>(0,px(a.u,d)/D+eps-D/2);
                Z f=max<Z>(0,py(a.u,d)/D+eps-D/2);
                if(sq(e)+sq(f)<sq(D/2)) mask[pos(i,j)]|=a.hold;
            }
    }
    // A bit still clear means this center cell is not proved excluded.
    for(int b:{1,2,4}){
        vector<int> nearby;
        int rough=0,free=0;
        for(int i=L;i<=U;i++)for(int j=L;j<=U;j++){
            auto &flag=mask[pos(i,j)];
            if(flag&b)continue;
            rough++;
            P t=ctr(i,j);
            nearby.clear();
            for(int p=0;p<328;p++)if(h[p].hold&b){
                Z r2=sq(t.x-h[p].m.x)+sq(t.y-h[p].m.y);
                if(r2<sq(3*D/2))nearby.push_back(p);
            }
            if(clear(t,nearby)){free++;cout<<b<<' '<<i<<' '<<j<<'\n';}
            else flag|=b;
        }
        cerr<<"mask "<<b<<" rough "<<rough<<" unresolved "<<free<<" cumulative CPU "<<clock()*1.0/CLOCKS_PER_SEC<<"\n";
        if(b==1 && free>0)return 9;
    }
}
