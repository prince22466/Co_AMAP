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
constexpr int M=1000000,W=10841670,N=64,K=8;
int C[N],S[N],wall[N],gap[N/2+1];
struct Ob {int x,y,c,s,r,g[N],h[N];} obs[115]; int no;
// Closed integer endpoints in microunits. Masks list surviving angular sectors.
struct Box {int l,r,b,t; U m;};

U arc[N][N/2+1];

// x,y are doubled midpoint differences and u,v are full coordinate widths.
static inline int maxp(int x,int y,int u,int v,int c,int s) {
  return int((std::abs(I(x)*c+I(y)*s)+I(u)*std::abs(c)+I(v)*std::abs(s))/(2*M));
}
static inline int sep(int x,int y,int u,int v,int c,int s) {
  return std::max(maxp(x,y,u,v,c,s),maxp(x,y,u,v,-s,c));
}
static inline bool no_disk(int x,int y,int u,int v){
 I a=std::abs(x)+u,b=std::abs(y)+v;return a*a+b*b<4*I(M)*M;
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
static inline U reach(int k,int g){
 if(g<gap[0])return 0;
 int lo=0,hi=N/2;
 while(lo<hi){int m=(lo+hi+1)/2;if(g>=gap[m])lo=m;else hi=m-1;}
 return arc[k][lo];
}
// At least one of the two cores' own axes must separate. For fixed k,
// admissible partners on its axes are a circular arc, since gap is monotone.
bool filter(Box& a,Box& b){
 int x=a.l+a.r-b.l-b.r,y=a.b+a.t-b.b-b.t,u=a.r-a.l+b.r-b.l,v=a.t-a.b+b.t-b.b;
 if(no_disk(x,y,u,v))return false;
 // distance above sqrt(2) for some pair of centers: safe to skip.
 if(I(std::abs(x)+u)*(std::abs(x)+u)+I(std::abs(y)+v)*(std::abs(y)+v)>8*I(M)*M)return true;

 for(U q=a.m|b.m;q;q&=q-1){
  int k=low(q);U bit=U(1)<<k;
  U r=reach(k,sep(x,y,u,v,C[k],S[k]));
  if(((bit&a.m)&&(r&b.m))||((bit&b.m)&&(r&a.m)))return true;
 }
 return false;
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
#include <bitset>
constexpr int MAX=4096;
using Bits=std::bitset<MAX>;
Box node[MAX];
Bits edge[MAX]; int nn=0,target; long long edges=0,expanded=0,checked_cells=0;
void collect(Box b,int width) {
  checked_cells++;
  if(!unary(b))return;
  b.m=clear(b);
  if(!b.m)return;
  if(b.r-b.l>width||b.t-b.b>width){
    if(b.r-b.l>b.t-b.b){int x=(b.l+b.r)/2;Box a=b;a.r=x;b.l=x;collect(a,width);collect(b,width);}
    else {int x=(b.b+b.t)/2;Box a=b;a.t=x;b.b=x;collect(a,width);collect(b,width);}
    return;
  }
  assert(no_disk(0,0,2*(b.r-b.l),2*(b.t-b.b))&&nn<MAX);
  node[nn++]=b;
}
int saved[K];
long long byDepth[K+1];
bool excludes(Bits avail,int depth=0) {
  expanded++;byDepth[depth]++;
  if(depth==target)return false;
  // Proper color classes of the necessary-compatibility graph. A clique
  // can take at most one node per class. Process ordered prefixes only.
  int need=target-depth;
  std::vector<std::pair<int,int>> order;
  Bits rem=avail;
  int color=0;
  while(rem.any()){
    color++;
    Bits local=rem;
    while(local.any()) {
      int v=local._Find_first();local.reset(v);rem.reset(v);
      local &= ~edge[v];
      order.emplace_back(v,color);
    }
  }
  while(!order.empty()){
    auto [i,col]=order.back();order.pop_back();
    if(col<need)break;
    avail.reset(i);
    Bits nxt=avail&edge[i];
    if(int(nxt.count())+1<need)continue;
    saved[depth]=i;
    if(!excludes(nxt,depth+1))return false;
  }
  return true;
}
void cert(Bits domain,int cap,int side){
  target=cap;
  assert(!excludes(domain));
  std::printf("relaxed %d %zu %d",side,domain.count(),cap);
  for(int i=0;i<cap;i++){
    assert(domain.test(saved[i]));
    for(int j=0;j<i;j++)assert(edge[saved[i]].test(saved[j]));
    std::printf(" %d",saved[i]);
  }
  std::printf("\n");
  target=cap+1;expanded=0;std::fill(byDepth,byDepth+K+1,0);
  assert(excludes(domain));
  std::printf("excluded %d %d %lld",side,target,expanded);
  for(int i=0;i<=target;i++)std::printf(" %lld",byDepth[i]);
  std::printf("\n");
}
int main(){
 int n;assert(std::scanf("%d%d",&n,&no)==2&&n==N&&(no==103||no==99));
 int width=no==103?6250:35000;
 const int cut=6660000;

 for(int i=0;i<n;i++)assert(std::scanf("%d%d%d",C+i,S+i,wall+i)==3);
 for(int j=0;j<=N/2;j++){
  assert(std::scanf("%d",gap+j)==1);
  if(j)assert(gap[j]>=gap[j-1]);
  for(int i=0;i<n;i++){
   for(int a=-j;a<=j;a++)arc[i][j]|=U(1)<<((i+a+n)%n);
  }
 }
 for(int j=0;j<no;j++){
  auto &p=obs[j];
  assert(std::scanf("%d%d%d%d%d",&p.x,&p.y,&p.c,&p.s,&p.r)==5);
  for(int i=0;i<n;i++)assert(std::scanf("%d%d",p.g+i,p.h+i)==2);
 }

 for(int x=M/2;x<W-M/2;x+=4*width)
 for(int y=M/2;y<W-M/2;y+=4*width)
   collect({x,std::min(W-M/2,x+4*width),y,std::min(W-M/2,y+4*width),~U(0)},width);
 printf("cells %lld nodes %d held %d\n",checked_cells,nn,no);
 Bits part[2];
 for(int j=0;j<2;j++){
   int l=W,r=0,b=W,t=0,m=0;
   for(int i=0;i<nn;i++){
    auto p=node[i];
    assert(p.r<=cut||p.l>=cut);
    if(j!=(p.r<=cut?0:1))continue;
    part[j].set(i);
    l=std::min(l,p.l);r=std::max(r,p.r);b=std::min(b,p.b);t=std::max(t,p.t);m++;
   }
   printf("pod %d %d %d %d %d %d %lld\n",j,m,l,r,b,t,I(r-l)*(r-l)+I(t-b)*(t-b));
 }
 Bits avail;
 for(int i=0;i<nn;i++){
   avail.set(i);
   for(int j=0;j<i;j++){
     Box a=node[i],b=node[j];
     if(disks(a,b)&&filter(a,b)){
       edge[i].set(j);edge[j].set(i);edges++;
     }
   }
 }
 printf("edges %lld\n",edges);fflush(stdout);
 assert((part[0]&part[1]).none()&&(part[0]|part[1])==avail);
 long long cross=0;
 for(int i=0;i<nn;i++)if(part[0].test(i))cross+=(edge[i]&part[1]).count();
 printf("joint %d %lld %zu\n",cut,cross,part[0].count()*part[1].count());
 cert(part[0],no==103?1:4,0);cert(part[1],no==103?1:4,1);cert(avail,no==103?2:7,2);
 return 0;
}
