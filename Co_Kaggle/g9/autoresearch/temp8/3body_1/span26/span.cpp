// Integer interval contractor. Centers are closed real intervals scaled by Q,
// not grid occupancy: floor lower endpoints, ceil upper endpoints.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cassert>
using namespace std;
using Z=int64_t;
constexpr int N=26,P=325,Q=10000000,B=28050000,PER=1920;
constexpr double UNIT=3.1415926535897932384626433832795/960.;
struct Intv {int a,b;};
struct Tile{Intv x,y,t;};
struct Box{Tile s[N];double cost; int id,depth;};
struct Choice{Box b; int axis[P];};
static_assert(sizeof(Tile)==6*sizeof(int));
int co0[PER],co1[PER],hh[PER];
inline int mod(int a){return (a+3840)%PER;}
inline int csmin(int a,int b){
 if((a+3840+960)/PER!=(b+3840+960)/PER)return -Q;
 return min(co0[mod(a)],co0[mod(b)]);
}
inline Intv cr(Intv r,int k){
 int a=r.a+k,b=r.b+k;
 return {csmin(a,b),-csmin(a+960,b+960)};
}
inline int hl(int a,int b) {
 if((a+3840)/480!=(b+3840)/480)return Q/2;
 return min(hh[mod(a)],hh[mod(b)]);
}
inline Z peak(Intv x,Intv u){
 return max(max((Z)x.a*u.a,(Z)x.a*u.b),max((Z)x.b*u.a,(Z)x.b*u.b));
}
inline int floordiv(Z p,Z q){return int(p/q-(p%q<0));}
inline Intv prune(Intv d,Intv trig,Z required){
 // Max(a*d,b*d) >= required. If the slope changes sign,
 // keep the union hull (not a guessed half of the solution).
 if(trig.a>0){
   int v=required>=0?trig.b:trig.a;
   Z test=(Z)d.a*v;
   if(test<required && (Z)d.b*v>=required)d.a=max(d.a,floordiv(required,v));
 }
 if(trig.b<0){
   int v=required>=0?-trig.a:-trig.b;
   Z test=(Z)(-d.b)*v;
   if(test<required && (Z)(-d.a)*v>=required)d.b=min(d.b,-floordiv(required,v));
 }
 return d;
}
inline void hull(Intv &z,Intv r){z.a=min(z.a,r.a);z.b=max(z.b,r.b);}
struct Span{Intv x,y;int mask;};
inline Span support(const Tile &p,const Tile &q,bool whole){
 Span z{{100000000,-100000000},{100000000,-100000000},0};
 const Intv x={p.x.a-q.x.b,p.x.b-q.x.a},y={p.y.a-q.y.b,p.y.b-q.y.a};
 Z need=(Z)Q*(Q/2+hl(p.t.a-q.t.b,p.t.b-q.t.a));
 for(int k=0;k<8;++k){
   Intv th=k<4?p.t:q.t;
   Intv u=cr(th,480*(k%4)),v=cr(th,480*(k%4-1));
   Z X=peak(x,u),Y=peak(y,v);
   if(X+Y<need)continue;
   z.mask|=1<<k;
   if(!whole)return z;
   hull(z.x,prune(x,u,need-Y));hull(z.y,prune(y,v,need-X));
 }
 return z;
}
inline void tighten(Intv &x,Intv &y,Intv d){
 x.a=max(x.a,y.a+d.a);x.b=min(x.b,y.b+d.b);
 y.a=max(y.a,x.a-d.b);y.b=min(y.b,x.b-d.a);
}
inline bool ok(const Tile &p){return p.x.a<=p.x.b && p.y.a<=p.y.b && p.t.a<=p.t.b;}
inline bool walls(Tile &p){
 int v=B-hl(p.t.a,p.t.b);
 for(auto t:{&p.x,&p.y}){t->a=max(t->a,-v);t->b=min(t->b,v);}
 return ok(p);
}
inline bool bisect_t(Tile &p,const Tile &q){
 if(p.t.b<=p.t.a+1)return true;
 int mid=(p.t.a+p.t.b+3840)/2-1920;
 Tile l=p,r=p;l.t.b=mid;r.t.a=mid;
 bool low=walls(l)&&support(l,q,false).mask;
 bool high=walls(r)&&support(r,q,false).mask;
 if(!low&&!high)return false;
 if(!low)p.t.a=mid;
 if(!high)p.t.b=mid;
 return true;
}
inline int contract(Box &b,int *calls){
 for(int sweep=0;sweep<4;++sweep){
  auto prev=b;++*calls;
  for(auto &p:b.s)if(!walls(p))return 1;
  for(int i=0;i<N;++i)for(int j=i+1;j<N;++j){
    Tile &p=b.s[i],&q=b.s[j];
    // Center separation on any one coordinate beyond sqrt(2)
    // already separates every orientation.
    if(max({p.x.a-q.x.b,q.x.a-p.x.b,p.y.a-q.y.b,q.y.a-p.y.b})>14142136)continue;
    auto h=support(p,q,true); if(!h.mask)return 2;
    tighten(p.x,q.x,h.x);tighten(p.y,q.y,h.y);
    if(!ok(p)||!ok(q))return 3;
    if(!bisect_t(p,q)||!bisect_t(q,p))return 4;
  }
  if(!memcmp(b.s,prev.s,sizeof(b.s)))break;
 }
 return 0;
}
inline double half(double a){return .5*(abs(sin(a))+abs(cos(a)));}
inline double sq(double x){return x*x;}
bool describe(Choice &ch){
 auto &b=ch.b;double c[N][3],v=0;int idx=0;
 for(int i=0;i<N;++i){
  auto p=b.s[i];
  c[i][0]=.5*(p.x.a+p.x.b)/Q;c[i][1]=.5*(p.y.a+p.y.b)/Q;c[i][2]=.5*UNIT*(p.t.a+p.t.b);
  for(int j=0;j<2;++j)v+=sq(max(0.,abs(c[i][j])+half(c[i][2])-2.805));
 }
 for(int i=0;i<N;++i)for(int j=i+1;j<N;++j){
   auto r=support(b.s[i],b.s[j],true);if(!r.mask)return false;
   double best=-1e30;int which=-1;
   double x=c[i][0]-c[j][0],y=c[i][1]-c[j][1];
   for(int k=0;k<8;++k)if(r.mask>>k&1){
     double a=c[k<4?i:j][2]+480*(k%4)*UNIT;
     double gap=cos(a)*x+sin(a)*y-.5-half(c[i][2]-c[j][2]);
     if(gap>best)best=gap,which=k;
   }
   ch.axis[idx++]=which;v+=sq(min(best,0.));
 }
 b.cost=v;return true;
}
inline bool lessbox(const Box &a,const Box &b){return a.cost<b.cost || (a.cost==b.cost&&a.id<b.id);}
inline bool split(Box b,int *rank,int var,Box &l,Box &r){
 // Two middle spans first. Alternate position x and y between
 // opposing ends and take angles on the same contacts when allowed.
 int anchor=b.depth%(var?24:16);
 for(int j=0;j<(var?78:52);++j){
  int token=(anchor+j)%(var?78:52);
  int block=token/(var?3:2);
  int component=token%(var?3:2);
  int i=rank[block],k=(var&&component==0)?2:((component-var+block)%2);
  Intv x=k==2?b.s[i].t:k==0?b.s[i].x:b.s[i].y;
  if(x.b-x.a<2)continue;
  int m=x.a+(x.b-x.a)/2;
  l=b;r=b;l.depth=r.depth=b.depth+1;
  auto at=[&](Box &q)->Intv&{return k==2?q.s[i].t:k==0?q.s[i].x:q.s[i].y;};
  at(l).b=at(r).a=m;return true;
 }
 return false;
}
extern "C" int run(int *input,int *rank,int *trig,int var,int *stats,int *out,double *cost){
 for(int j=0;j<PER;++j)co0[j]=trig[j*2],hh[j]=trig[j*2+1];
 Box seed={};memcpy(seed.s,input,sizeof(seed.s));
 vector<Box> todo{seed},kept;
 vector<Choice> pool[16],used;
 int count=0;
 while(!todo.empty()&&count<4096){
  kept.clear();
  for(auto b:todo){
    if(count==4096){++stats[9];continue;}
    b.id=count++;int status=contract(b,&stats[6]);
    if(status){++stats[status];continue;}
    Choice ch;ch.b=b;
    if(!describe(ch)){++stats[5];continue;}
    stats[7]=max(stats[7],b.depth);
    kept.push_back(ch.b);pool[b.id/256].push_back(ch);++stats[0];
  }
  sort(kept.begin(),kept.end(),lessbox);
  if(kept.size()>96){stats[8]+=kept.size()-96;kept.resize(96);}
  todo.clear();
  for(auto b:kept){
    Box l,r;
    if(split(b,rank,var,l,r))todo.push_back(l),todo.push_back(r);else ++stats[9];
  }
 }
 stats[9]+=todo.size();stats[10]=count;
 for(auto &set:pool){
  sort(set.begin(),set.end(),[](auto &a,auto &b){return lessbox(a.b,b.b);});
  for(auto &z:set){
   bool seen=false;
   for(auto &u:used){
     if(memcmp(u.axis,z.axis,sizeof(z.axis)))continue;
     bool equal=true;
     for(int i=0;i<N;++i){
       auto a=u.b.s[i].t,b=z.b.s[i].t;
       if(a.a+a.b!=b.a+b.b){equal=false;break;}
     }
     if(equal){seen=true;break;}
   }
   if(seen)continue;
   int t=used.size();int *a=out+t*(N*6+P+2);
   memcpy(a,z.b.s,sizeof(z.b.s));memcpy(a+N*6,z.axis,sizeof(z.axis));
   a[6*N+P]=z.b.id;a[6*N+P+1]=z.b.depth;cost[t]=z.b.cost;
   used.push_back(z);break;
  }
 }
 return used.size();
}
