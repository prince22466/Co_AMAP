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
constexpr int M=1000000,W=13535534,N=64;
int D[N],E[N],nga[N/2+1];U edge[N][N/2+1];
int C[N],S[N],wall[N];
struct Ob {int x,y,c,s,r,dr,g[N],h[N];} obs[220]; int no;
// Closed integer endpoints in microunits. Masks list surviving angular sectors.
struct Box {int l,r,b,t; U m;};

// x,y are doubled midpoint differences and u,v are full coordinate widths.
// Threshold slack: 48 microunits for retained roles, 90 for pair endpoints.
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

#include <array>
using std::max;using std::min;using std::array;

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
   U l=0;
   for(int a:{k,(k+1)%N}){
      // At least one endpoint normal meets the weakened threshold.
      int t=sep(x,y,u,v,D[a],E[a],0);
      if(t>=nga[0])l|=edge[a][std::upper_bound(nga,nga+N/2+1,t)-nga-1];
   }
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
constexpr int NB=128;
struct Group{Box fine[64];U m;};
Group p[NB];
int nn=0,depth=0;
U adj[NB][64][NB];
long long exactcalls=0;
// A group retains up to 64 fine cells; Slot.m indexes cells, not angles.
struct Slot{int j;U m;};
using SSet=array<Slot,MAX>;
U support(Slot a,int j){U out=0;for(U q=a.m;q;q&=q-1)out|=adj[a.j][low(q)][j];return out;}
// Preserve all present cells that still have a supported mate in every
// other selected group. Iterate to a fixed point.
bool ac(SSet&s,int n){
 bool change=true;
 while(change){
  change=false;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(i!=j){
    U u=s[j].m&support(s[i],s[j].j);
    if(!u)return false;
    if(u!=s[j].m){s[j].m=u;change=true;}
  }
 }
 return true;
}
Box envelope(Slot a){
 Box b{W,0,W,0,0};
 for(U q=a.m;q;q&=q-1){
   auto t=p[a.j].fine[low(q)];
   b.l=min(b.l,t.l);b.r=max(b.r,t.r);b.b=min(b.b,t.b);b.t=max(b.t,t.t);b.m|=t.m;
 }
 return b;
}
// Exhaust each complete group selection by mask bisection. A surviving
// single-cell tuple goes to a second interval bisection stage.
int calls=0;
bool refine(Set s,int n){
 if(++calls>200000){for(int i=0;i<n;i++)printf("%d %d %d %d %016llx\n",s[i].l,s[i].r,s[i].b,s[i].t,(unsigned long long)s[i].m);puts("BUDGET");exit(3);}
 if(!viable(s,n,2))return false;
 int p=0;for(int i=1;i<n;i++)if(area(s[i])>area(s[p]))p=i;
 if(area(s[p])<=400){
  puts("survives");
  for(int i=0;i<n;i++)printf("%d %d %d %d %016llx\n",s[i].l,s[i].r,s[i].b,s[i].t,(unsigned long long)s[i].m);
  return true;
 }
 auto t=s;
 if(s[p].r-s[p].l>s[p].t-s[p].b)s[p].r=t[p].l=(s[p].l+s[p].r)/2;
 else s[p].t=t[p].b=(s[p].t+s[p].b)/2;
 return refine(s,n)||refine(t,n);
}
bool exact(SSet s,int n){
 if(++exactcalls>1300000){puts("exact budget");exit(3);}
 if(!ac(s,n))return false;
 Set t{};
 int k=-1,wide=0;
 for(int i=0;i<n;i++){
   t[i]=envelope(s[i]);
   if((s[i].m&(s[i].m-1))&&area(t[i])>wide)k=i,wide=area(t[i]);
 }
 if(!viable(t,n,1))return false;
 if(k<0)return refine(t,n);
 bool x=t[k].r-t[k].l>t[k].t-t[k].b;
 int z=x?t[k].l+t[k].r:t[k].b+t[k].t;
 U left=0;
 for(U q=s[k].m;q;q&=q-1){auto b=p[s[k].j].fine[low(q)];if((x?b.l+b.r:b.b+b.t)<z)left|=U(1)<<low(q);}
 if(!left||left==s[k].m)left=s[k].m&-s[k].m;
 auto r=s;r[k].m=left;s[k].m^=left;
 return exact(r,n)||exact(s,n);
}
using List=array<Slot,NB>;
// Each possible group set occurs once in descending index order.
bool dfs(List a,int t,SSet s,int n){
 if(++scrib>1000000){puts("dfs budget");exit(3);}
 depth=max(depth,n);
 if(n==target){cliques++;return exact(s,n);}
 while(t+n>=target){
   Slot u=a[--t];s[n]=u;auto r=s;
   if(!ac(r,n+1))continue;
   List l{};int m=0;
   for(int i=0;i<t;i++){
     auto h=a[i];
     for(int j=n;j>=0&&h.m;j--)if(j==n||r[j].m!=s[j].m)h.m&=support(r[j],h.j);
     if(h.m)l[m++]=h;
   }
   if(m+n+1<target)continue;
   // Greedy cover of remaining groups by classes. Within a class no
   // two current cell masks have an edge, so at most one seat is paid.
   int classes=0;
   std::array<int,NB> who;
   for(int i=0;i<m&&classes+n+1<target;i++){
      unsigned denied=0;
      for(int j=0;j<i;j++){
        unsigned bit=1u<<who[j];
        if(!(denied&bit)&&(support(l[i],l[j].j)&l[j].m))denied|=bit;
      }
      who[i]=__builtin_ctz(~denied);
      classes=max(classes,who[i]+1);
   }
   if(classes+n+1>=target&&dfs(l,m,r,n+1))return true;
 }
 return false;
}
// Each adjacency bit says only that the pair cannot yet be ruled out.
bool burn(){
 List l{};
 for(int i=0;i<nn;i++){
   l[i]={i,p[i].m};
   for(int j=0;j<i;j++){
     for(U x=p[i].m;x;x&=x-1)
     for(U y=p[j].m;y;y&=y-1){
       auto a=p[i].fine[low(x)],b=p[j].fine[low(y)];
       if(paircut(a,b)){adj[i][low(x)][j]|=U(1)<<low(y);adj[j][low(y)][i]|=U(1)<<low(x);}
     }
   }
 }
 return dfs(l,nn,{},0);
}
int main(){ setbuf(stdout, nullptr);
 int n,width,xl,xr,yl,yr;
 for(int k=0;k<N;k++)assert(scanf("%d%d",D+k,E+k)==2);
 for(int j=0;j<=N/2;j++){
  assert(scanf("%d",nga+j)==1);
  if(j)assert(nga[j]>=nga[j-1]);
  for(int k=0;k<N;k++)for(int a=-j-1;a<=j;a++)edge[k][j]|=U(1)<<((k+a+N)%N);
 }
 assert(scanf("%d%d%d%d",&xl,&xr,&yl,&yr)==4&&500000<=xl&&xr<=W-500000&&500000<=yl&&yr<=W-500000);
 assert(std::scanf("%d%d%d%d",&width,&target,&n,&no)==4&&n==N&&no<=220&&target<=MAX);
 for(int i=0;i<n;i++)assert(std::scanf("%d%d%d",C+i,S+i,wall+i)==3);

 for(int j=0;j<no;j++){
  auto &p=obs[j];
  assert(std::scanf("%d%d%d%d%d%d",&p.x,&p.y,&p.c,&p.s,&p.r,&p.dr)==6);
  for(int i=0;i<n;i++)assert(std::scanf("%d%d",p.g+i,p.h+i)==2);
 }

 assert(width>0&&width<=80000);
 int nf=0;
 for(int x=xl;x<xr;x+=8*width)
 for(int y=yl;y<yr;y+=8*width){
   Group g{};
   for(int k=0;k<64;k++){
     int l=x+k%8*width,r=y+k/8*width;
     if(l>=xr||r>=yr)continue;
     Box b{l,min(xr,l+width),r,min(yr,r+width),~U(0)};
     if(!prune(b)||!prune(b))continue;
     {g.m|=U(1)<<k;g.fine[k]=b;nf++;}
   }
   if(g.m){assert(nn<NB);p[nn++]=g;}
 }
 printf("coarse %d fine %d\n",nn,nf);fflush(stdout);
 bool ans=burn(); printf("refines %d\n",calls);
 printf("dfs %lld depth %d cliques %lld exact %lld unresolved %d\n",scrib,depth,cliques,exactcalls,ans);
}



