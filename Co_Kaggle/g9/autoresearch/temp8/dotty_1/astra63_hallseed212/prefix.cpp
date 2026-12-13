#include <chrono>
#include <set>
#include "../astra63_birthbound212/geometry.hpp"
using sat::M,sat::W;
using Clock=std::chrono::steady_clock;
const auto start=Clock::now();
struct Stop{const char *why;};
long long bf=0,satcalls=0,expanded=0,cut=0,dfs=0,ang=0,extensions=0,cost=0,nleaf=0;
long long explored[12],out[12][5],charged[12],opened[12];
inline void monitor(){
 if((++cost&32767)!=0)return;
 if(cost>270000000||bf>90000000||satcalls>3200000||expanded>900000||
    cut>200000000||dfs>820000000||ang>2000000||extensions>400000)throw Stop{"work"};
 if(clock()>10.0*CLOCKS_PER_SEC)throw Stop{"cpu"};
 if(chrono::duration<double>(Clock::now()-start).count()>17)throw Stop{"elapsed"};
}

int dx,dr,width,D;
struct P{int x,y,c,s;} obs[NN];
struct Rect{int x,y,r,t;};
struct Group{Mask X;vector<Rect> v,g[2];};
vector<Group> G;
vector<int> adj[NN];
Mask hood[NN];
I sq(int a){return (I)a*a;}
bool far(Rect a,Rect b){return sq(max(a.r-b.x,b.r-a.x))+sq(max(a.t-b.y,b.t-a.y))>=sq(M);}
bool hit(Rect a,P p){
 int x=a.x+a.r-2*p.x,y=a.y+a.t-2*p.y;
 int d=width+2*dx+2;
 if(sq(abs(x)+d)+sq(abs(y)+d)<4*sq(M))return true;
 if(dr<0)return false;
 if(abs(x)>3*M||abs(y)>3*M)return false;
 I z=(I)d*(abs(p.c)+abs(p.s));
 int A=(abs((I)x*p.c+(I)y*p.s)+z)/(2*M)+5;
 int B=(abs((I)y*p.c-(I)x*p.s)+z)/(2*M)+5;
 int a0=A+(I)B*dr/M+1,b0=B+(I)A*dr/M+1;
 return sq(max(0,a0-M/2))+sq(max(0,b0-M/2))<sq(M/2);
}
void groups(){
 map<U,int> codes;
 int count=0,n1=0;
 vector<int> xs;
 for(int x=M/2;x<W-M/2;x+=width){
   xs.clear();for(int i=0;i<NN;i++)if(abs(obs[i].x-x)<=1500000)xs.push_back(i);
   for(int y=M/2;y<W-M/2;y+=width){
     Rect a{x,y,x+width,y+width};
     U h=0;int k=0;
     for(int i:xs)if(abs(obs[i].y-y)<=1500000&&hit(a,obs[i])){h=h*256+1+i;k++;}
     assert(k);
     if(k>D)continue;
     int id=codes.emplace(h,(int)G.size()).first->second;
     if(id==(int)G.size()){
       G.push_back({});
       int i=h%256-1;
       for(;h;h>>=8){
          int j=h%256-1;
          G[id].X[j]=1;
          adj[j].push_back(id);
          if(i!=j)hood[i][j]=hood[j][i]=1;
       }
     }
     G[id].v.push_back(a);count++;n1+=k==1;
   }
 }
 int sizes[]={20000000,400000};
 int n=0;
 for(auto& q:G){
   for(int level=0;level<2;level++){
    int z=sizes[level];map<int,Rect> b;
    for(Rect a:q.v){
      Rect &p=b.emplace(a.x/z*10000+a.y/z,a).first->second;
      p.x=min(a.x,p.x);p.y=min(a.y,p.y);p.r=max(a.r,p.r);p.t=max(a.t,p.t);
    }
    for(auto& pair:b){
       auto a=pair.second;
       if(far(a,a)){assert(level==0);continue;}
       q.g[level].push_back(a);
    }
   }
   if(q.g[0].empty())q.g[0]=q.g[1];
   n+=q.g[0].size();
 }
 printf("cell %d single %d mask %zu boxes %d\n",count,n1,G.size(),n);
}
bool clique(U a,int k,const U *e){
 ++cut;monitor();if(!a)return false;
 if(k==1)return true;
 while(__builtin_popcountll(a)>=k){
   int i=__builtin_ctzll(a);a&=a-1;
   if(clique(a&e[i],k-1,e))return true;
 }
 return false;
}
bool possible(const vector<int>& ids,int l,int k){
 Rect p[63];U e[63]{};
 int n=0;
 for(int id:ids)for(Rect a:G[id].g[l]){
   if(n==63)return true;
   for(int i=0;i<n;i++)if(far(a,p[i]))e[i]|=U(1)<<n;
   p[n++]=a;
 }
 return clique((U(1)<<n)-1,k,e);
}
struct Node{
 Rect b;int l=0,r=0;
};
vector<Node> tree;
int split(vector<Rect>& v,int a,int b){
 Rect u=v[a];assert(a<b);
 for(int j=a+1;j<b;j++){
    Rect h=v[j];
    u.x=min(u.x,h.x);u.r=max(u.r,h.r);u.t=max(u.t,h.t);u.y=min(u.y,h.y);
 }
 int i=tree.size();tree.push_back({u});
 if(b==a+1)return i;
 bool axis=u.r-u.x>u.t-u.y;
 int mid=(a+b)/2;
 nth_element(v.begin()+a,v.begin()+mid,v.begin()+b,[&](Rect h,Rect k){return axis?tie(h.x,h.y)<tie(k.x,k.y):tie(h.y,h.x)<tie(k.y,k.x);});
 int l=split(v,a,mid),r=split(v,mid,b);tree[i].l=l;tree[i].r=r;
 return i;
}
vector<vector<int>> roots;
void prepare(){
 for(auto&q:G){
   roots.emplace_back();auto& r=roots.back();
   int t=split(q.v,0,q.v.size());
   auto visit=[&](auto &visit,int p)->void{
      auto a=tree[p];if(!far(a.b,a.b))r.push_back(p);
      else visit(visit,a.l),visit(visit,a.r);
   };
   visit(visit,t);
 }
}
using State=array<int,NT+1>;
bool sharp=false;
Mask core,paid;
vector<Mask> exported;
sat::Ob original[NN];
sat::Box cacheb[1000000];
int cache_stamp[1000000],stamp=0;
struct Choice{array<U,NT+1> m;};
using PairList=U[NT+1][NT+1][64];
PairList edges;
// Common angular-bin assignment, not common retained-neighbor motions.
bool angles(Choice&v,int h){
 ++ang;monitor();int k=-1,n=65;
 for(int i=0;i<h;i++){
    int t=__builtin_popcountll(v.m[i]);
    if(!t)return false;if(t>1&&t<n)k=i,n=t;
 }
 if(k<0){
    for(int i=0;i<h;i++)for(int j=0;j<i;j++)
      if(!(edges[i][j][sat::low(v.m[i])]&v.m[j]))return false;
    return true;
 }
 for(U a=v.m[k];a;a&=a-1){
   auto w=v;int z=sat::low(a);w.m[k]=U(1)<<z;
   for(int j=0;j<h;j++)if(j!=k)w.m[j]&=edges[k][j][z];
   if(angles(w,h)){v=w;return true;}
 }
 return false;
}
void dump(Mask a){for(int i=a._Find_first();i<NN;i=a._Find_next(i))printf(" %d",i);}
bool leaf(sat::Box* q,State x,int h){
 ++nleaf;
 // Require 3 passes of common per-seat filters, then one independent angle CSP.
 for(int pass=0;pass<3;pass++)for(int i=0;i<h;i++){
   if(!sat::prune(q[i]))return false;
   for(int j=0;j<i;j++)if(!sat::paircut(q[j],q[i]))return false;
 }
 Choice v{};
 for(int i=0;i<h;i++){
    v.m[i]=q[i].m;
    for(int j=0;j<h;j++)if(i!=j){
       for(U m=q[i].m;m;m&=m-1){
           auto a=q[i],b=q[j];int k=sat::low(m);
           a.m=U(1)<<k;
           edges[i][j][k]=sat::paircut(a,b)?b.m:0;
       }
    }
 }
 if(!angles(v,h))return false;
 if(exported.size()<12&&find(exported.begin(),exported.end(),paid)==exported.end()){
    exported.push_back(paid);printf("candidate %d core",h);dump(core);printf(" paid");dump(paid);printf("\n");
    for(int i=0;i<h;i++){
       auto a=q[i];auto b=tree[x[i]].b;assert(!tree[x[i]].l);
       printf("seat %d %d %d %d %d %d %llu %d\n",b.x,b.y,a.l,a.r,a.b,a.t,(unsigned long long)a.m,sat::low(v.m[i]));
    }
    fflush(stdout);
 }
 return true;
}
struct Open{}; long long local_bf=0,skipDisk[12],skipSharp[12];
bool room(State x,int h){
 if(++local_bf>(h<=4?8000000:250000))throw Open{};
 ++bf;monitor();
 int k=-1;I z=0;
 for(int i=0;i<h;i++){
   auto a=tree[x[i]];
   for(int j=0;j<i;j++){
     auto b=tree[x[j]];
     I far2=sq(max(a.b.r-b.b.x,b.b.r-a.b.x))+sq(max(a.b.t-b.b.y,b.b.t-a.b.y));
     if(far2<sq(M))return false;
     if(!a.l&&!b.l)continue;
     int u=max({a.b.x-b.b.r,b.b.x-a.b.r,0}),v=max({a.b.y-b.b.t,b.b.y-a.b.t,0});
     I tight=sq(M)-sq(u)-sq(v);if(tight<=z)continue;
     int l=a.l?max(a.b.r-a.b.x,a.b.t-a.b.y):0,r=b.l?max(b.b.r-b.b.x,b.b.t-b.b.y):0;
     z=tight;k=l>r?i:j;
   }
 }
 if(sharp){
   ++satcalls;
   sat::Box q[NT+1];int wide=0,s=-1;
   for(int i=0;i<h;i++){
     auto p=tree[x[i]];auto b=p.b;
     if(cache_stamp[x[i]]!=stamp){
       auto& v=cacheb[x[i]];v={b.x,b.r,b.y,b.t,~U(0)};
       if(!sat::prune(v))v.m=0;
       cache_stamp[x[i]]=stamp;
     }
     q[i]=cacheb[x[i]];
     if(!q[i].m)return false;
     int t=max(b.r-b.x,b.t-b.y);
     if(p.l&&t>wide)s=i,wide=t;
     for(int j=0;j<i;j++)if(!sat::paircut(q[j],q[i]))return false;
   }
   if(k<0)k=s;
   if(k<0)return leaf(q,x,h);
 }
 if(k<0)return true;
 auto v=tree[x[k]];x[k]=v.l;
 if(room(x,h))return true;
 x[k]=v.r;
 return room(x,h);
}
Mask owners[63];
bool counted(U a,int k,const U *e,const int *p,State x,int h,Mask seen,Mask dup){
 ++dfs;monitor();if(k==0)return dup.count()==(size_t)h-1&&room(x,h);
 while(__builtin_popcountll(a)>=k){
   int i=__builtin_ctzll(a);a&=a-1;
   auto v=seen|owners[i];
   if(k>1&&v.count()<(size_t)h+1)continue;
   x[h]=p[i];
   if(counted(a&e[i],k-1,e,p,x,h+1,v,dup|(seen&owners[i])))return true;
 }
 return false;
}
bool branch(const vector<int>& ids,int k){
 int p[63];U e[63]{};
 int n=0;
 for(int id:ids)for(int a:roots[id]){
   if(n==63)throw Stop{"rootOverflow"};
   for(int i=0;i<n;i++)if(far(tree[a].b,tree[p[i]].b))e[i]|=U(1)<<n;
   owners[n]=G[id].X;p[n++]=a;
 }
 return counted((U(1)<<n)-1,k,e,p,{},0,{},{});
}

bool extras(Mask H,const vector<int>& ids,int h){
 Mask near;
 for(int i=0;i<NN;i++)if(!H[i]){
    for(int id:ids)for(int j:roots[id]){
      Rect r=tree[j].b;
      auto p=obs[i]; int z=1500000;
      if(p.x+z>=r.x&&p.x-z<=r.r&&p.y+z>=r.y&&p.y-z<=r.t)near[i]=1;
    }
 }
 int extra=D-h;
 assert((int)near.count()>=extra);
 paid=core=H;
 bool any=false;
 auto search=[&](auto &search,Mask bits,int extra)->void{
   if(extra==0){
      ++charged[h];++extensions;++stamp;monitor();
      sat::no=0;
      for(int i=near._Find_first();i<NN;i=near._Find_next(i))
         if(!paid[i])sat::obs[sat::no++]=original[i];
      try{local_bf=0;if(branch(ids,h+1)){any=true;++opened[h];}}catch(const Open&){++skipSharp[h];}
      return;
   }
   for(int i=bits._Find_first();bits.count()>=(size_t)extra;i=bits._Find_first()){
      bits[i]=0;paid[i]=1;
      search(search,bits,extra-1);
      paid[i]=0;
   }
 };
 search(search,near,extra);return any;
}
int limit=5;
void visit(Mask H,Mask rim,Mask skip,int h,int root){
  ++expanded;monitor();if(limit==6)explored[h]++;
  if((limit==6&&h<=3)||(limit==4&&h==4)){
  vector<int> ids;
  Mask seen;
  for(int i=H._Find_first();i<NN;i=H._Find_next(i))
    for(int id:adj[i]){
      auto &b=G[id].X;
      if((b&~H).none()&&b._Find_first()==(size_t)i){ids.push_back(id);if(b.count()>=2)seen|=b;}
    }
  if((seen==H||h==1)) {
    ++out[h][0];int z=0;
    for(;z<2;z++){if(!possible(ids,z,h+1))break;++out[h][z+1];}
    try{local_bf=0;if(z==2&&branch(ids,h+1)){++out[h][3];z++;}}catch(const Open&){++skipDisk[h];}
    if(z==3){sharp=true;if(extras(H,ids,h)){++out[h][4];z++;}sharp=false;}

  }
  }
  if(h==limit)return;
  while(rim.any()){
    int j=rim._Find_first();
    rim[j]=0;skip[j]=1;
    auto b=H;b[j]=1;
    visit(b,rim|(hood[j]&~skip),skip,h+1,root);
  }
}

int main(){
 assert(scanf("%d%d%d%d",&width,&dx,&dr,&D)==4&&D==6&&dx==10000&&dr==10000&&width==20000);
 for(auto&p:obs)assert(scanf("%d%d%d%d",&p.x,&p.y,&p.c,&p.s)==4);
 assert(sat::init()==width&&sat::no==NN);
 copy_n(sat::obs,NN,original);
 const char *status="through4Only";
 try{
   groups();prepare();assert(tree.size()<1000000);
   Mask prev;vector<int> order{108,134,161,11,162,210,141,105,14};
   for(int i=0;i<NN;i++)if(find(order.begin(),order.end(),i)==order.end())order.push_back(i);
   for(limit=6;limit>=4;limit-=2){prev.reset();for(int i:order){
      Mask a;a[i]=prev[i]=1;
      visit(a,hood[i]&~prev,prev,1,i);}
   }
 }catch(const Stop &s){status=s.why;}
 for(int i=1;i<=D;i++)if(skipDisk[i]||skipSharp[i]){if(status[0]=='c'&&status[1]=='o')status="partial";}
 printf("status %s\n",status);
 printf("calls %lld branches %lld satcalls %lld subsets %lld cliques %lld dfs %lld angular %lld leaves %lld\n",cost,bf,satcalls,expanded,cut,dfs,ang,nleaf);
 for(int j=1;j<=D;j++)printf("h %d connected %lld incidence %lld coarse0 %lld coarse1 %lld disk %lld open %lld extensions %lld open_extensions %lld lost_disk %lld lost_sat %lld\n",j,explored[j],out[j][0],out[j][1],out[j][2],out[j][3],out[j][4],charged[j],opened[j],skipDisk[j],skipSharp[j]);
}
