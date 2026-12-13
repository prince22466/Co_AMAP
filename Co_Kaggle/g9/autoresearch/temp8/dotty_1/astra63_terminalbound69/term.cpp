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
constexpr int M=1000000,W=8827200,N=64,K=8;
int C[N],S[N],wall[N],gap[N/2+1];
struct Ob {int x,y,c,s,r,g[N],h[N];} obs[65]; int no;
// Closed integer endpoints in microunits. Masks list surviving angular sectors.
struct Box {int l,r,b,t; U m;};
struct Set {Box a[K]; int n;};
U arc[N][N/2+1];
long long visited, dead, trials;
int depth_used=0;
long long limit;
double budget;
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
 U ma=0,mb=0;
 for(U q=a.m|b.m;q;q&=q-1){
  int k=low(q);U bit=U(1)<<k;
  U r=reach(k,sep(x,y,u,v,C[k],S[k]));
  if((bit&a.m)&&(r&b.m)){ma|=bit;mb|=r&b.m;}
  if((bit&b.m)&&(r&a.m)){mb|=bit;ma|=r&a.m;}
  if(ma==a.m&&mb==b.m) return true;
 }
 a.m=ma;b.m=mb;
 return ma&&mb;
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
  auto p=obs[k];int rr=p.r+2;
  if(p.x+rr+M<=a.l||p.x-rr-M>=a.r||p.y+rr+M<=a.b||p.y-rr-M>=a.t)continue;
  Box b{p.x-rr,p.x+rr,p.y-rr,p.y+rr,0};
  if(!disks(a,b))return false;
 }
 return true;
}
bool reduce(Set &s){
 int n=s.n;
 for(int k=0;k<8;k++){
  bool changed=false;Set last=s;
  for(int j=n-1;j>=0;j--){
   if(!unary(s.a[j]))return false;
   for(int i=j-1;i>=0;i--){
    if(!disks(s.a[i],s.a[j])||!filter(s.a[i],s.a[j]))return false;
   }
  }
  for(int j=0;j<n;j++){
   Box &a=s.a[j];Box b=last.a[j];
   if(a.l!=b.l||a.r!=b.r||a.b!=b.b||a.t!=b.t){
    if(!(a.m=clear(a)))return false;
    changed=true;
   }
   changed|=a.m!=b.m;
  }
  if(!changed)break;
 }
 return true;
}
bool check(Set s,int depth) {
 visited++;depth_used=std::max(depth,depth_used);
 if((visited&4095)==0&&(visited>limit||double(clock())>budget*CLOCKS_PER_SEC)){
  std::printf("TIME %lld %d %.5f\n",visited,int(trials),double(clock())/CLOCKS_PER_SEC);std::exit(2);
 }
 if(!reduce(s)){dead++;return true;}
 int pick=-1,side=0,width=0;
 for(int i=0;i<s.n;i++){
  Box b=s.a[i];
  int w=std::max(b.r-b.l,b.t-b.b);
  if(w>width){pick=i;side=(b.r-b.l>=b.t-b.b);width=w;}
 }
 if(width<=500){
  std::printf("UNRESOLVED %lld %d %.5f\n",visited,depth,double(clock())/CLOCKS_PER_SEC);
  for(int i=0;i<s.n;i++){auto a=s.a[i];std::printf("%d %d %d %d %016llx\n",a.l,a.r,a.b,a.t,(unsigned long long)a.m);}
  return false;
 }
 Box a=s.a[pick];
 int cut=side?(a.l+a.r)/2:(a.b+a.t)/2;
 for(int h=0;h<2;h++){
  Box p=a;
  if(side)(h?p.l:p.r)=cut;else(h?p.b:p.t)=cut;
  p.m=clear(p);
  if(p.m){s.a[pick]=p;if(!check(s,depth+1))return false;}
 }
 return true;
}
Box basis[100];int nb=0,target;
// Distinct centers must occupy distinct root boxes (diameter < 1).
// Process unlabeled subsets. Prune a prefix only by necessary conditions.
bool sets(Set s,int j0){
 if(s.n==target){trials++;return check(s,0);}
 for(int j=j0;j<=nb-(target-s.n);j++){
  Set t=s;t.a[t.n++]=basis[j];
  if(reduce(t)&&!sets(t,j+1))return false;
 }
 return true;
}
int main(int argc,char**argv){
 assert(argc>=3);target=std::atoi(argv[1]);budget=std::atof(argv[2]);limit=20000000;
 assert(target==8); int ymax=3350000; int xmin=6150000; int n;assert(std::scanf("%d%d",&n,&no)==2&&n==N&&no==56);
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
 for(int i=xmin;i<8327200;i+=620000)
 for(int j=500000;j<ymax;j+=620000){
  Box b{i,std::min(i+620000,8327200),j,std::min(j+620000,ymax),~U(0)};
  assert(no_disk(0,0,2*(b.r-b.l),2*(b.t-b.b)));
  b.m=clear(b);
  if(b.m)basis[nb++]=b;
 }
 bool ok=sets(Set{},0);
 std::printf("%s nb=%d target=%d roots=%lld visited=%lld dead=%lld depth=%d\n",ok?"CLOSED":"OPEN",nb,target,trials,visited,dead,depth_used);
 return !ok;
}
