#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>
#include <cstdlib>
#ifdef NDEBUG
#error Assertions required
#endif
using namespace std;
constexpr int M=1000000,MAX=128;
struct Tile {int i,x,y;}; Tile core[16];int n,L,z,h,K,dx,dt;
int H[MAX],pitch;
using Vec=array<int,6*MAX>;
int flo(int n,int d){return n/d-(n%d<0);}
int ceilq(int n,int d){return -flo(-n,d);}
struct Cell{
 int xl,xr,yl,yr;
 bool wall(){
  const int w=L-700000+dx+dt+2;
  for(int j=0;j<n;j++){
   auto Q=core[j];
   if(Q.x+xr < -w || Q.x+xl>w || Q.y+yr< -w || Q.y+yl>w)return true;
  }
  return false;
 }
 // axis = 0 fixes world x and walks along y. axis = 1 vice versa.
 pair<int,int> probe(int axis,int t){
  pair<int,int> bars[16];int m=0;
  for(int j=0;j<n;j++){
   auto Q=core[j]; int a,b;
   if(!axis){
    int u=t-Q.x-xr,v=t-Q.x-xl;
    if(u>710000||v< -710000)continue;
    a=Q.y+yr+max(ceilq(-h-4*u,3),ceilq(-h+3*v,4));
    b=Q.y+yl+min(flo(h-4*v,3),flo(h+3*u,4));
   }else{
    int u=t-Q.y-yr,v=t-Q.y-yl;
    if(u>710000||v< -710000)continue;
    a=Q.x+xr+max(ceilq(-h-3*u,4),ceilq(-h+4*v,3));
    b=Q.x+xl+min(flo(h-3*v,4),flo(h+4*u,3));
   }
   a=max(a,-L);b=min(b,L);if(a<b)bars[m++]={a,b};
  }
  sort(bars,bars+m);
  int last=-L,loc=0,pool=0;
  for(int i=0;i<=m;i++){
   int u=(i<m?bars[i].first:L),gap=max(0,u-last);
   loc+=gap/z;pool+=gap;
   if(i<m)last=max(last,bars[i].second);
  }
  return {loc,pool/z};
 }
 Vec result(){
  Vec out{};
  for(int axis=0;axis<2;axis++){
   int *D=out.data()+axis*K,*U=D+2*K,*P=U+2*K;
   for(int i=0;i<6+axis;i++){
    int best=1000;
    for(int k=0;k<K;k++){
     int j=axis?K-1-k:k;
     auto r=probe(axis,(axis?6-i:i-6)*pitch+H[j]);
     U[j]+=r.first; P[j]+=r.second;
     best=min(best,D[j]+r.first);
     D[j]=best;
    }
   }
  }
  return out;
 }
};
struct Sig{Cell s;Vec v;};
// Expose only nondominated upper signatures. Domination across one
// family is required only for its two opposite line orientations.
using Front=vector<Sig>;
void add(Front&F,Cell s,const Vec&v,int start,int len){
 auto le=[&](const Vec&a,const Vec&b){for(int i=start;i<start+len;i++)if(a[i]>b[i])return false;return true;};
 for(auto&u:F)if(le(v,u.v))return;
 for(int k=int(F.size())-1;k>=0;k--)if(le(F[k].v,v)){
  if(k+1<int(F.size()))F[k]=F.back();
  F.pop_back();
 }
 F.push_back({s,v});
}
int cross(const Vec&A,const Vec&B,int i){
 int best=999;
 for(int j=0;j<K;j++)best=min(best,A[i+j]+B[i+j+K]);
 return best;
}
void report(Front&F,int start,int len){
 int bound=0,uniform=0,mono=0,decomp=0;
 for(auto&A:F){
  int idx=start;
  for(auto&B:F){
    int ca=cross(A.v,B.v,idx),cb=cross(B.v,A.v,idx);
    bound=max(bound,min(ca,cb));mono=max(mono,ca);
    if(start==0)decomp=max(decomp,A.v[K-1]+B.v[K]);
  }
 }
 if(!start) for(int j=0;j<K;j++){
  int x=0,y=0;
  for(auto&A:F)x=max(x,A.v[j]),y=max(y,A.v[K+j]);
  uniform=(j?min(uniform,x+y):x+y);
 }
 printf("%zu %d %d %d %d\n",F.size(),bound,mono,uniform,decomp);
 for(auto&A:F){
  printf("%d %d %d %d",A.s.xl,A.s.xr,A.s.yl,A.s.yr);
  for(int j=start;j<start+len;j++)printf(" %d",A.v[j]);
  printf("\n");
 }
}
int main(){
 int xl,xr,yl,yr,step,all;
 assert(scanf("%d%d%d%d%d%d%d%d%d%d%d%d",&n,&L,&z,&dx,&dt,&K,&xl,&xr,&yl,&yr,&step,&all)==12);
 assert(n<=16&&0<n&&L>=6700000&&L<=6800000&&z<=M&&z>990000);
 assert(K>=2&&K<=MAX&&step>0&&dx>=0&&dx<100000&&dt>=0&&dt<100000);
 h=2500000-7*(dx+2)-3*dt;
 for(int j=0;j<n;j++)assert(scanf("%d%d%d",&core[j].i,&core[j].x,&core[j].y)==3);
 pitch=z-1;int end=7*pitch-L-1;
 assert(end>0&&2*end<pitch);
 for(int j=0;j<K;j++)H[j]=end-int(2LL*end*j/(K-1));
 Front FD,FU,FP;int cnt=0,wall=0;
 for(int x=xl;x<xr;x+=step)for(int y=yl;y<yr;y+=step){
  Cell s{x,min(x+step,xr),y,min(y+step,yr)};
  ++cnt;
  if(s.wall()){++wall;continue;}
  auto v=s.result();
  add(FD,s,v,0,K*2);
  if(all){add(FU,s,v,K*2,K*2);add(FP,s,v,K*4,K*2);}
 }
 printf("%d %d\n",cnt,wall);
 report(FD,0,2*K);
 if(all){report(FU,2*K,2*K);report(FP,4*K,2*K);}
}

