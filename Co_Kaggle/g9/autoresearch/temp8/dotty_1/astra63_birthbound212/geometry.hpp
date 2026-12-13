#include <algorithm>
#ifdef NDEBUG
#error Run the certificate with assertions enabled.
#endif
#include <cstdint>
#include <cstdio>
#include <array>
#include <vector>
#include <map>
#include <numeric>
#include <bitset>
#include <cassert>
#include <cmath>
#include <ctime>
using namespace std;
using I=int64_t;
using U=uint64_t;
constexpr int NN=211,NT=8;
using Mask=bitset<NN>;
namespace sat {
constexpr int M=1000000,W=15000000,N=64;
int C[N],S[N],wall[N],gap[N/2+1];
struct Ob {int x,y,c,s,r,dr,g[N],h[N];} obs[320]; int no;
// Closed integer endpoints in microunits. Masks list surviving angular sectors.
struct Box {int l,r,b,t; U m;};

// x,y are doubled midpoint differences and u,v are full coordinate widths.
// Pair support has 48 microunits of deliberate numerical slack; see README.
static inline int maxp(int x,int y,int u,int v,int c,int s) {
  return int((std::abs(I(x)*c+I(y)*s)+I(u)*std::abs(c)+I(v)*std::abs(s))/(2*M));
}
static inline int sep(int x,int y,int u,int v,int c,int s,int angle=12272) {
  int a=maxp(x,y,u,v,c,s),b=maxp(x,y,u,v,-s,c);return std::max(a,b)+int(I(std::min(a,b))*angle/M);
}

static inline int low(U x){return __builtin_ctzll(x);}
Mask excluded;
U clear(Box a){
 int u=a.r-a.l,v=a.t-a.b;
 int h=std::min({W-a.l,W-a.b,a.r,a.t});
 U mask=a.m;
 for(U q=mask;q;q&=q-1){int k=low(q); if(wall[k]>h) mask&=~(U(1)<<k);}
 for (int j=0;j<no&&mask;j++){
  if(excluded[j])continue;
  const auto& p=obs[j];
  int x=a.l+a.r-2*p.x,y=a.b+a.t-2*p.y;
  if (std::abs(x)>3*M+u||std::abs(y)>3*M+v)continue;
  int i=u+2*p.r,b=v+2*p.r;
  int h0=sep(x,y,i,b,p.c,p.s,std::max(0,p.dr));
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
  if(excluded[k])continue;
  const auto &p=obs[k];if(p.dr<0)continue;int rr=p.r+2;
  if(p.x+rr+M<=a.l||p.x-rr-M>=a.r||p.y+rr+M<=a.b||p.y-rr-M>=a.t)continue;
  Box b{p.x-rr,p.x+rr,p.y-rr,p.y+rr,0};
  if(!disks(a,b))return false;
 }
 return true;
}

#include <array>
using std::max;using std::min;using std::array;
U arc[N][N/2+1];
int target;
long long cliques=0,scrib=0;
static inline int area(Box a){return max(a.r-a.l,a.t-a.b);}
static inline bool prune(Box&a){
 if(!unary(a))return false;
 a.m=clear(a);return a.m;
}
// Enforce pair separation using both axis pairs, keeping admissible bearing bins.
bool paircut(Box&a,Box&b){
 if(!disks(a,b))return false;
 int x=a.l+a.r-b.l-b.r,y=a.b+a.t-b.b-b.t,u=a.r-a.l+b.r-b.l,v=a.t-a.b+b.t-b.b;
 if(std::abs(x)>=3*M+u||std::abs(y)>=3*M+v)return true;
 int X=std::abs(x)+u,Y=std::abs(y)+v;
 if(I(X)*X+I(Y)*Y<4*I(M)*M)return false;
 U f=0,g=0;
 for(U q=a.m|b.m;q;q&=q-1){
   int k=low(q);U bit=U(1)<<k;
   int t=sep(x,y,u,v,C[k],S[k]);
   if(t<gap[0])continue;
   U l=arc[k][std::upper_bound(gap,gap+N/2+1,t)-gap-1];
   if((a.m&bit)&&(b.m&l)){f|=bit;g|=b.m&l;}
   if((b.m&bit)&&(a.m&l)){g|=bit;f|=a.m&l;}
   if(f==a.m&&g==b.m)return true;
 }
 a.m=f;b.m=g;return f&&g;
}

using namespace std;
int init(){
 int n,width;
 assert(std::scanf("%d%d%d%d",&width,&target,&n,&no)==4&&n==N&&no<=NN&&target<=40);
 for(int i=0;i<n;i++)assert(std::scanf("%d%d%d",C+i,S+i,wall+i)==3);
 for(int j=0;j<=N/2;j++){
  assert(std::scanf("%d",gap+j)==1);
  if(j)assert(gap[j]>=gap[j-1]);
  for(int i=0;i<n;i++)for(int a=-j;a<=j;a++)arc[i][j]|=U(1)<<((i+a+n)%n);
 }
 for(int j=0;j<no;j++){
  auto &p=obs[j];
  assert(std::scanf("%d%d%d%d%d%d",&p.x,&p.y,&p.c,&p.s,&p.r,&p.dr)==6);
  for(int i=0;i<n;i++)assert(std::scanf("%d%d",p.g+i,p.h+i)==2);
 }
 return width;
}
}

