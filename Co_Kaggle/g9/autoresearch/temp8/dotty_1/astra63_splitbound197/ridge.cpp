#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <array>
using namespace std;
using I=int64_t;using U=uint64_t;
const int n=64,D=18,M=1000000,K=40;
int c[n],s[n],gap[n/2+1],qm[n],tv[D],idx[D];
int grid,w,hak,tip,spacing;
using Ang=array<U,n>;
struct Slot{U cost[3]={};U f[K+1]={};};
static int pmax(int x,int y,int c,int s,int w){
 return (abs(I(x)*c+I(y)*s)+I(w)*(abs(c)+abs(s)))/M;
}
static int sep(int x,int y,int k,int w){
 int u=pmax(x,y,c[k],s[k],w),v=pmax(x,y,-s[k],c[k],w);
 return max(u,v)+I(min(u,v))*12272/M;
}
int main(){
#ifdef NDEBUG
#error Run the proof with assertions enabled.
#endif
 assert(scanf("%d%d%d%d%d",&grid,&w,&hak,&tip,&spacing)==5&&grid>0&&grid<=50);
 for(int i=0;i<n;i++)assert(scanf("%d%d%d",c+i,s+i,qm+i)==3);
 for(int i=0;i<=n/2;i++)assert(scanf("%d",gap+i)==1);
 for(int i=0;i<D;i++)assert(scanf("%d%d",tv+i,idx+i)==2);
 assert(grid*w==2*hak&&hak<=150000&&spacing==707107&&w%2==0);
 int m=2*grid+1,r=grid*grid;
 // Every cell has the same width. Only the relative cell indices
 // affect a transition. T maps a starting angular bit to every
 // ending bit that might admit either square's separating normal.
 vector<Ang> T(m*m);
 for(int i=1-grid;i<grid;i++)for(int j=1-grid;j<grid;j++){
    int x=spacing+i*w,y=spacing+j*w;
    auto& A=T[(i+grid)*m+j+grid];
    int v[n];for(int k=0;k<n;k++)v[k]=sep(x,y,k,w);
    assert(x>w&&y>w);
    if(I(x+w)*(x+w)+I(y+w)*(y+w)<I(M-5)*(M-5))continue;
    for(int k=0;k<n;k++)for(int l=0;l<n;l++)if(max(v[k],v[l])>=gap[min(abs(k-l),n-abs(k-l))])A[k]|=U(1)<<l;
 }
 vector<Slot> prev(r);
 int omit=0,all=0;
 for(int d=0;d<D;d++){
    // cost[a]: angular mask requiring at least a departed teeth.
    // f[p]: possible bearings after paying at most p weighted units.
    vector<Slot> cur(r);
    int nr=K+1,unit=2;
    for(int i=0;i<r;i++){
        auto &b=cur[i];
        if(idx[d]==-1)b.cost[0]=~U(0); // no assigned tooth
        else{
         int e=tv[d]-idx[d],x=e-hak+i%grid*w+w/2,y=e-hak+i/grid*w+w/2;
         for(int k=0;k<n;k++){
           int a=0;
           for(int h:{-tip,tip}){
             int X=x+h,Y=y-h;
             int v=max(sep(X,Y,k,w/2),max(abs(X),abs(Y))+w/2);
             a+=v<qm[k];
           }
           b.cost[a]|=U(1)<<k;
         }
        }
        unit=min(unit,b.cost[0]?0:b.cost[1]?1:2);
        array<U,K+1> in{};
        // A missing preceding ridge role breaks adjacency. In that case
        // all incoming angles are deliberately allowed. Otherwise union
        // the masks for every possible preceding cell at its lowest cost.
        for(int p=omit;p<=K;p++)in[p]=~U(0);
        for(int j=0;j<r&&omit>0;j++){
          auto &a=prev[j];
          auto &A=T[(i%grid-j%grid+grid)*m+(i/grid-j/grid+grid)];
          U visited=0;
          for(int p=all;p<omit&&p<=K;p++){
            U z=a.f[p]&~visited;visited|=z;
            U mask=0;
            for(;z;z&=z-1)mask|=A[__builtin_ctzll(z)];
            in[p]|=mask;
          }
        }
        for(int p=1;p<=K;p++)in[p]|=in[p-1];
        for(int p=0;p<=K;p++){
          for(int a=0;a<3&&a<=p;a++)b.f[p]|=in[p-a]&b.cost[a];
          if(b.f[p])nr=min(nr,p);
        }
    }
    omit=all+2;all=min(nr,omit);
    assert(all<=2*(d+1));
    printf("%d %d %d %d %d\n",d,unit,nr,omit,all);
    prev.swap(cur);
 }
}
