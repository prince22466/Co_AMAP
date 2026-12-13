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
constexpr int M=1000000,W=14875961,N=64;
int C[N],S[N],wall[N],gap[N/2+1];
struct Ob {int x,y,c,s,r,dr,g[N],h[N];} obs[220]; int no;
// Closed integer endpoints in microunits. Masks list surviving angular sectors.
struct Box {int l,r,b,t; U m;};

// x,y are doubled midpoint differences and u,v are full coordinate widths.
static inline int maxp(int x,int y,int u,int v,int c,int s) {
  return int((std::abs(I(x)*c+I(y)*s)+I(u)*std::abs(c)+I(v)*std::abs(s))/(2*M));
}
static inline int sep(int x,int y,int u,int v,int c,int s,int angle=12272) {
  int a=maxp(x,y,u,v,c,s),b=maxp(x,y,u,v,-s,c);return std::max(a,b)+int(I(std::min(a,b))*angle/M);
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
  const auto &p=obs[k];if(p.dr<0)continue;int rr=p.r+2;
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


using std::max;using std::min;using std::array;
U arc[N][N/2+1];
int target;
long long calls=0,leaves=0,cliques=0,scrib=0;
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
constexpr int MAX=16;
using Set=array<Box,MAX>;
bool viable(Set&s,int n,int passes){
 for(int h=0;h<passes;h++){
   for(int i=0;i<n;i++)if(!prune(s[i]))return false;
   for(int i=0;i<n;i++)for(int j=0;j<i;j++)if(!paircut(s[i],s[j]))return false;
 }
 return true;
}
bool refine(Set s,int n){
 if(++calls>500000){puts("BUDGET");exit(3);}
 if(!viable(s,n,2))return false;
 int p=0;for(int i=1;i<n;i++)if(area(s[i])>area(s[p]))p=i;
 if(area(s[p])<=1000){
  puts("survives");
  for(int i=0;i<n;i++)printf("%d %d %d %d %016llx\n",s[i].l,s[i].r,s[i].b,s[i].t,(unsigned long long)s[i].m);
  return true;
 }
 auto t=s;
 if(s[p].r-s[p].l>s[p].t-s[p].b)s[p].r=t[p].l=(s[p].l+s[p].r)/2;
 else s[p].t=t[p].b=(s[p].t+s[p].b)/2;
 return refine(s,n)||refine(t,n);
}
vector<Box> pool;
bool dfs(Set s,int n,const vector<Box>&p){
  scrib++;
  if(n==target){cliques++;return refine(s,n);}
  if(n+int(p.size())<target)return false;
  // Greedy coloring of compatibility graph: at most one per color.
  vector<Box> group;
  vector<int> color;
  for(auto b:p){
    int i=0;
    for(;i<int(group.size());i++) {
      auto&a=group[i];int dx=max(a.r,b.r)-min(a.l,b.l),dy=max(a.t,b.t)-min(a.b,b.b);
      if(I(dx)*dx+I(dy)*dy<I(M)*M){
         a.l=min(a.l,b.l);a.r=max(a.r,b.r);a.t=max(a.t,b.t);a.b=min(a.b,b.b);break;
      }
    }
    if(i==int(group.size()))group.push_back(b);
    color.push_back(i);
  }
  if(n+int(group.size())<target)return false;
  vector<Box> remain;
  for(int i=int(group.size())-1;i>=0&&i+n+1>=target;i--)for(int k=0;k<int(p.size());k++){
    if(color[k]!=i)continue;
    auto t=s;t[n]=p[k];
    if(!viable(t,n+1,1))continue;
    remain.clear();
    for(int j=0;j<int(p.size());j++)if(color[j]<i){
       auto a=p[j],b=t[n];
       if(paircut(a,b))remain.push_back(a);
    }
    if(dfs(t,n+1,remain))return true;
  }
  return false;
}
int main(){
 int n,width;
 assert(std::scanf("%d%d%d%d",&width,&target,&n,&no)==4&&n==N&&no<=220&&target<=MAX);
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
 assert(width<=500000);
 for(int x=M/2;x<W-M/2;x+=width)
 for(int y=M/2;y<W-M/2;y+=width){
   Box b{x,min(W-M/2,x+width),y,min(W-M/2,y+width),~U(0)};
   if(prune(b)&&prune(b))pool.push_back(b);
 }
 bool ans=dfs({},0,pool);
 printf("cells %d nodes %lld complete %lld refined %lld unresolved %d\n",int(pool.size()),scrib,cliques,calls,ans);
}

