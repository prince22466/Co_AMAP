#include <algorithm>
#ifdef NDEBUG
#error Run the certificate with assertions enabled.
#endif
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <cstdlib>
#include <cmath>
#include <ctime>
using U=uint64_t;
using I=int64_t;
constexpr int M=1000000,W=9833820,N=64;
int C[N],S[N],wall[N],gap[N/2+1];
struct Ob {int x,y,c,s,r,g[N],h[N];} obs[115]; int no;
// Closed integer endpoints in microunits. Masks list surviving angular sectors.
struct Box {int l,r,b,t; U m;};

// x,y are doubled midpoint differences and u,v are full coordinate widths.
static inline int maxp(int x,int y,int u,int v,int c,int s) {
  return int((std::abs(I(x)*c+I(y)*s)+I(u)*std::abs(c)+I(v)*std::abs(s))/(2*M));
}
static inline int sep(int x,int y,int u,int v,int c,int s) {
  return std::max(maxp(x,y,u,v,c,s),maxp(x,y,u,v,-s,c));
}

static inline int low(U x){return __builtin_ctzll(x);}
U clear(Box a){
 int u=a.r-a.l,v=a.t-a.b;
 int h=std::min({W-a.l,W-a.b,a.r,a.t});
 U mask=a.m;
 for(U q=mask;q;q&=q-1){int k=low(q); if(wall[k]>h) mask&=~(U(1)<<k);}
 for (int j=0;j<no&&mask;j++){
  const auto& p=obs[j];
  int x=a.l+a.r-2*p.x,y=a.b+a.t-2*p.y;
  if (std::abs(x)>3*M+u||std::abs(y)>3*M+v)continue;
  int i=u+2*p.r,b=v+2*p.r;
  int h0=sep(x,y,i,b,p.c,p.s);
  for(U q=mask;q;q&=q-1){
   int k=low(q);
   if (h0<p.g[k]&&sep(x,y,i,b,C[k],S[k])<p.h[k])mask&=~(U(1)<<k);
  }
 }
 return mask;
}
static inline I magnitude(int a,int b){return std::max(std::abs(a),std::abs(b));}
// Independent of orientation, centers are >=1 apart. Shortfall on the
// other coordinate forces a minimum separation here. Contract only if
// one ordering is already impossible.
static inline bool clip(int& al,int& ar,int& bl,int& br,I dx){
 if(dx>=M)return true;
 I t=I(M)*M-dx*dx;
 int d=int(std::sqrt(double(t)));
 while (I(d)*d>t)--d;
 if(ar-bl<d){
  if(br-al<d)return false;
  ar=std::min(ar,br-d);bl=std::max(bl,al+d);
 }else if(br-al<d){
  al=std::max(al,bl+d);br=std::min(br,ar-d);
 }
 return al<=ar && bl<=br;
}
static inline bool disks(Box&a,Box&b){
 return clip(a.l,a.r,b.l,b.r,magnitude(a.b-b.t,a.t-b.b))&&clip(a.b,a.t,b.b,b.t,magnitude(a.l-b.r,a.r-b.l));
}
bool unary(Box&a){
 int h=1000000;for(U q=a.m;q;q&=q-1)h=std::min(h,wall[low(q)]);
 a.l=std::max(a.l,h);a.b=std::max(a.b,h);a.r=std::min(a.r,W-h);a.t=std::min(a.t,W-h);
 if(a.l>a.r||a.b>a.t)return false;
 for(int k=0;k<no;k++){
  const auto &p=obs[k];int rr=p.r+2;
  if(p.x+rr+M<=a.l||p.x-rr-M>=a.r||p.y+rr+M<=a.b||p.y-rr-M>=a.t)continue;
  Box b{p.x-rr,p.x+rr,p.y-rr,p.y+rr,0};
  if(!disks(a,b))return false;
 }
 return true;
}

#include <vector>
#include <array>
#include <tuple>
using std::vector;
using Z=long long;

int nmask,sector;long long cells=0,poses=0;
Z worst=1000000000000LL;

struct Marker {int x,y,w;};
vector<Marker> marks;
void cover(Box b,int width) {
 cells++;
 if(sector==1&&b.r<b.b)return; // right center x >= y
 if(sector==-1&&b.l>b.t)return; // left center x <= y
 if(!unary(b))return;
 b.m=clear(b);
 if(!b.m)return;
 int w=b.r-b.l,h=b.t-b.b;
 if(w>width||h>width){
   Box a=b;
   if(w>h){a.r=b.l=(a.l+a.r)/2;}else{a.t=b.b=(a.b+a.t)/2;}
   cover(a,width);cover(b,width);return;
 }
 for(U q=b.m;q;q&=q-1){
   int k=low(q);Z price=0;
   for(auto z:marks){
     int x=b.l+b.r-2*z.x,y=b.b+b.t-2*z.y;
     if(sep(x,y,w,h,C[k],S[k])<gap[0]/2)price+=z.w;
   }
   if(price<worst)worst=price;

   poses++;
 }
}
int main(){
 int n,width,m;
 assert(std::scanf("%d%d%d%d%d",&width,&nmask,&sector,&m,&n)==5&&n==N);
 assert(std::scanf("%d",&no)==1&&no<=87);

 for(int i=0;i<n;i++)assert(std::scanf("%d%d%d",C+i,S+i,wall+i)==3);
 for(int j=0;j<=N/2;j++){
  assert(std::scanf("%d",gap+j)==1);
  if(j)assert(gap[j]>=gap[j-1]);

 }
 for(int j=0;j<no;j++){
  auto &p=obs[j];
  assert(std::scanf("%d%d%d%d%d",&p.x,&p.y,&p.c,&p.s,&p.r)==5);
  for(int i=0;i<n;i++)assert(std::scanf("%d%d",p.g+i,p.h+i)==2);
 }

 Z total=0;
 for(int j=0;j<m;j++){
   Marker p;assert(std::scanf("%d%d%d",&p.x,&p.y,&p.w)==3);
   assert(0<=p.x&&p.x<=W&&0<=p.y&&p.y<=W&&p.w>0);marks.push_back(p);total+=p.w;
 }
 U mask=nmask==64 ?~U(0):((U(1)<<nmask)-1);
 for(int x=M/2;x<W-M/2;x+=4*width)
 for(int y=M/2;y<W-M/2;y+=4*width)
   cover({x,std::min(W-M/2,x+4*width),y,std::min(W-M/2,y+4*width),mask},width);
 printf("%lld %lld %lld %lld %lld\n",cells,poses,total,worst,worst?total/worst:-1);

}
