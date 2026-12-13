#include <algorithm>
#include <vector>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstdint>
using namespace std;
using L=long long;
constexpr int M=1000000,H=4497500,Z=999900,P=999800,V=80;
constexpr L R2=1LL*M*M;
struct B {int x,X,y,Y;};
struct Set { B z[V]{}; int n=0; };
int ax;
int Need[3][M+1];
int sqr(L n){
  int z=(int)sqrt((double)n);
  while(1LL*z*z>n)--z;
  while(1LL*(z+1)*(z+1)<=n)++z;
  return z;
}
void setup(){
 for(int c=0;c<=2;c++)for(int j=0;j<=M;j++){
    int u=c*Z/2,r=M-c*M/2, d=max(0,j-u);
    Need[c][j]=(j>=u+r?0:u+sqr(1LL*r*r-1LL*d*d));
 }
}
// All coordinates in closed micro-unit intervals. Need[h][j] uses h near-axis
// inscribed boxes and 2-h in-disks. Tighten only if one sign is ruled out.
long long pops,tries,boxes,sets,probes,attempts,simultaneous,spinprunes,admitted,prop_limits;
bool prop(Set &S,int seed){
 int n=S.n;
 int Q[V],np=0;
 bool mark[V]={};
 auto add=[&](int i){if(!mark[i])Q[np++]=i,mark[i]=true;};
 for(int i=seed;i<n;i++)add(i);
 int steps=0;
 while(np){
  int i=Q[--np];mark[i]=false;pops++;
  auto &a=S.z[i];
  if(++steps>8000){prop_limits++;return true;} // safely overretain on propagation limit
  for(int j=0;j<n;j++){
    if(i==j)continue;
    auto &b=S.z[j];
    if(a.x-b.X>=M||b.x-a.X>=M||a.y-b.Y>=M||b.y-a.Y>=M)continue;
    int x1=a.X-b.x,x2=b.X-a.x,y1=a.Y-b.y,y2=b.Y-a.y;
    int dx=max(x1,x2),dy=max(y1,y2);
    int h=(i<ax)+(j<ax);
    int nx=(dy>=M?0:Need[h][dy]),ny=(dx>=M?0:Need[h][dx]);
    if(nx>dx||ny>dy)return false;
    if(nx>0){
      if(x1<nx){
        if(b.x<a.x+nx)b.x=a.x+nx,add(j);
        if(a.X>b.X-nx)a.X=b.X-nx,add(i);
      }
      if(x2<nx){
        if(a.x<b.x+nx)a.x=b.x+nx,add(i);
        if(b.X>a.X-nx)b.X=a.X-nx,add(j);
      }
    }
    if(ny>0){
      if(y1<ny){
        if(b.y<a.y+ny)b.y=a.y+ny,add(j);
        if(a.Y>b.Y-ny)a.Y=b.Y-ny,add(i);
      }
      if(y2<ny){
        if(a.y<b.y+ny)a.y=b.y+ny,add(i);
        if(b.Y>a.Y-ny)b.Y=a.Y-ny,add(j);
      }
    }
    if(a.x>a.X||a.y>a.Y||b.x>b.X||b.y>b.Y)return false;
  }
 }
 return true;
}
bool add(Set &S,B b){
 S.z[S.n++]=b;
 return prop(S,S.n-1);
}
bool sep(B a,B b){
 L u=max(a.X-b.x,b.X-a.x),v=max(a.Y-b.y,b.Y-a.y);
 return u*u+v*v>=R2;
}
int scale,cutoff;
// Cover all free centers by boxes of diameter <1. No two free centers
// can use a box, even though several boxes may cover a single center.
void cells(const Set &S,B b,vector<B>&out){
 boxes++;
 Set q=S;
 if(!add(q,b))return;
 B u=q.z[q.n-1];
 if(u.X-u.x<=scale&&u.Y-u.y<=scale){out.push_back(u);return;}
 B v=u;
 if(u.X-u.x>u.Y-u.y){u.X=v.x=u.x+(u.X-u.x)/2;}
 else {u.Y=v.y=u.y+(u.Y-u.y)/2;}
 cells(S,u,out);cells(S,v,out);
}

constexpr int ang=32;
int ca[ang],sa[ang];
void angles(){for(int i=0;i<ang;i++)assert(scanf("%d %d",&ca[i],&sa[i])==2);}
int project(int c,int s,B v){
   L a=1LL*c*v.x,b=1LL*c*v.X,u=1LL*s*v.y,w=1LL*s*v.Y;
   return max(max(a,b)+max(u,w),-min(a,b)-min(u,w))/M+16;
}
// 32 closed angular arcs on the quarter-turn circle, centered t*pi/64.
// Every orientation in the arc contains the tested square, half-side hs.
// Other free and retained squares are relaxed to disks; assignments stay shared.
bool spin(Set&S,int start){
 for(int i=start;i<S.n;i++){
   B a=S.z[i];
   int wall=H-max({a.x,-a.X,a.y,-a.Y});
   B near[V];int nh=0,nu=0;
   for(int j=0;j<S.n;j++)if(j!=i){
     auto z=S.z[j];
     B v={a.x-z.X,a.X-z.x,a.y-z.Y,a.Y-z.y};
     if(max({v.x,-v.X,v.y,-v.Y})>=1450000)continue;
     if(max({-v.x,v.X,-v.y,v.Y})>2800000)continue;
     near[nh++]=v;nu+=(j<ax);
   }
   bool any=false;
   for(int t=0;t<ang;t++){
      int c=ca[t],s=sa[t];
      int hs=M/2-((394000+ang-1)/ang),norm=abs(c)+abs(s)-4;
      int wt=1LL*hs*norm/M;
      if(wt>wall)continue;
      int ort=hs+1LL*(Z/2)*norm/M;
      bool ok=true;
      for(int j=0;j<nh;j++){
         B v=near[j];int x=project(c,s,v),y=project(-s,c,v);
         if(j<nu){
           if(max({-v.x,v.X,-v.y,v.Y})<wt+Z/2 && max(x,y)<ort){ok=false;break;}
         }else{
           L u=max(0,x-hs),w=max(0,y-hs);
           if(u*u+w*w<R2/4){ok=false;break;}
         }
      }
      if(ok){any=true;break;}
   }
   if(!any)return false;
 }
 return true;
}

bool refine(Set &S,int start){
 probes++;if(!spin(S,start)){spinprunes++;return false;}
 int best=cutoff,id=-1;
 for(int i=start;i<S.n;i++){
    auto &u=S.z[i];int w=max(u.X-u.x,u.Y-u.y);
    if(w>best)best=w,id=i;
 }
 if(id==-1||probes>100000)return true;
 auto b=S.z[id];B c=b;
 if(b.X-b.x>b.Y-b.y){b.X=c.x=b.x+(b.X-b.x)/2;}
 else {b.Y=c.y=b.y+(b.Y-b.y)/2;}
 for(auto u:{b,c}){Set q=S;q.z[id]=u;if(prop(q,id)&&refine(q,start))return true;}
 return false;
}
// Enter free boxes one at a time retaining common tightened paid owners.
// The distance cutoff concerns distinct free square centers only.
bool choose(const Set &S,const vector<B>&P,int start,int remaining){
 if(remaining==0){
   sets++;Set q=S;return refine(q,start);
 }
 for(int i=0;i+remaining<=(int)P.size();i++){
    tries++;
    Set q=S;
    if(!add(q,P[i]))continue;
    vector<B> next;
    for(int j=i+1;j<(int)P.size();j++)if(sep(q.z[S.n],P[j]))next.push_back(P[j]);
    if(choose(q,next,start,remaining-1))return true;
 }
 return false;
}
B own(int k){
 int x=P*(2*(k%8)-7)/2,y=P*(2*(k/8)-7)/2;
 return {max(x-Z/2,-H+Z/2),min(x+Z/2,H-Z/2),max(y-Z/2,-H+Z/2),min(y+Z/2,H-Z/2)};
}
Set held{};
vector<int>active;
int go(L missing,int target){
 Set q{};
 for(int i=0;i<(int)active.size();i++)if(!(missing>>i&1))q.z[q.n++]=own(active[i]);
 ax=q.n;
 for(int i=0;i<held.n;i++)q.z[q.n++]=held.z[i];
 
 if(!prop(q,0))return 0;
 int k=target-q.n;
 vector<B>P;
 cells(q,{-H+M/2,H-M/2,-H+M/2,H-M/2},P);
 if((int)P.size()<k)return 0;
 attempts++;
 probes=0;
 return choose(q,P,q.n,k)?P.size():0;
}
int main(){
 angles();setup();int n,drop,goal,sample1,sample2;
 assert(scanf("%d %d %d %d %d %d %d %d",&held.n,&n,&drop,&goal,&scale,&cutoff,&sample1,&sample2)==8);
 assert(n==48&&held.n==23&&drop>=0&&drop<=2&&scale==220000&&cutoff==4000);
 assert(goal==73||goal==72||(goal==71&&drop==2&&sample1>=0&&sample2>sample1));
 for(int i=0;i<held.n;i++){auto &v=held.z[i];assert(scanf("%d %d %d %d",&v.x,&v.X,&v.y,&v.Y)==4);}
 for(int i=0;i<n;i++){int v;assert(scanf("%d",&v)==1);active.push_back(v);}
 int tot=0,open=0;
 for(int i=(drop?0:-1);i<(drop?n:0);i++)for(int j=drop>=2?i+1:-1;j<(drop>=2?n:0);j++){
    if(sample1>=0&&(i!=sample1||j!=sample2))continue;
    L m=(i<0?0:1LL<<i)|(j<0?0:1LL<<j);
    auto before=sets;
    int r=go(m,goal);tot++;if(r)open++;
    if(sets>before)simultaneous++;
 }
 printf("%d %d %lld %lld %lld %lld %lld %lld %lld %lld\n",tot,open,pops,boxes,tries,sets,attempts,simultaneous,spinprunes,prop_limits);
}

