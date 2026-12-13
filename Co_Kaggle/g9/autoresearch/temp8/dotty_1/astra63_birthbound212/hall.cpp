#include "geometry.hpp"
using sat::M,sat::W;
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
 if(!a)return false;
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
long long bf=0,satcalls=0;bool sharp=false;
bool room(State x,int h){
 ++bf;
 int k=-1;I z=0;
 for(int i=0;i<h;i++){
   auto a=tree[x[i]];
   for(int j=0;j<i;j++){
     auto b=tree[x[j]];
     if(!far(a.b,b.b))return false;
     const int dx=max({a.b.x-b.b.r,b.b.x-a.b.r,0}),dy=max({a.b.y-b.b.t,b.b.y-a.b.t,0});
     I tight=sq(M)-sq(dx)-sq(dy);
     if(tight<=z||(!a.l&&!b.l))continue;
     int l=a.l?max(a.b.r-a.b.x,a.b.t-a.b.y):0,r=b.l?max(b.b.r-b.b.x,b.b.t-b.b.y):0;
     z=tight;k=l>r?i:j;
   }
 }
 if(sharp){
   ++satcalls;
   sat::Box q[NT+1];int wide=0,s=-1;
   for(int i=0;i<h;i++){
     auto p=tree[x[i]];auto b=p.b;
     q[i]={b.x,b.r,b.y,b.t,~U(0)};
     if(!sat::prune(q[i]))return false;
     int t=max(b.r-b.x,b.t-b.y);
     if(p.l&&t>wide)s=i,wide=t;
     for(int j=0;j<i;j++)if(!sat::paircut(q[j],q[i]))return false;
   }
   for(int i=0;i<h;i++){
     if(!sat::prune(q[i]))return false;
     for(int j=0;j<i;j++)if(!sat::paircut(q[j],q[i]))return false;
   }
   if(k<0)k=s;
 }
 if(k<0)return true;
 auto v=tree[x[k]];x[k]=v.l;
 if(room(x,h))return true;
 x[k]=v.r;
 return room(x,h);
}
Mask owners[63];
bool counted(U a,int k,const U *e,const int *p,State x,int h,Mask seen,Mask dup){
 if(k==0)return dup.count()==(size_t)h-1&&room(x,h);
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
   if(n==63)return true;
   for(int i=0;i<n;i++)if(far(tree[a].b,tree[p[i]].b))e[i]|=U(1)<<n;
   owners[n]=G[id].X;p[n++]=a;
 }
 return counted((U(1)<<n)-1,k,e,p,{},0,{},{});
}
long long charged[12];
bool extras(Mask H,const vector<int>& ids,int h){
 Mask near;
 if(D>h){
   for(int i=0;i<NN;i++)if(!H[i]){
     for(int id:ids)for(int j:roots[id]){
       Rect r=tree[j].b;
       auto p=obs[i]; int z=1500000;
       if(p.x+z>=r.x&&p.x-z<=r.r&&p.y+z>=r.y&&p.y-z<=r.t)near[i]=1;
     }
   }
 }
 sat::excluded=D==h?H:~near;
 auto search=[&](auto &search,Mask bits,int extra)->bool{
   if(extra==0){
      ++charged[h];
      if(branch(ids,h+1)){
       printf("expanded"); for(int i=sat::excluded._Find_first();i<NN;i=sat::excluded._Find_next(i))printf(" %d",i);
       printf("\n");return true;
      }
      return false;
   }
   for(int i=bits._Find_first();bits.count()>=(size_t)extra;i=bits._Find_first()){
      bits[i]=0;sat::excluded[i]=1;
      if(search(search,bits,extra-1))return true;
      sat::excluded[i]=0;
   }
   return false;
 };
 return search(search,near,min((int)near.count(),D-h));
}
long long explored[12],out[12][5];
int num_print=0;
void visit(Mask H,Mask rim,Mask skip,int h,int root){
  explored[h]++;
  vector<int> ids;
  Mask seen;
  for(int i=H._Find_first();i<NN;i=H._Find_next(i))
    for(int id:adj[i]){
      auto &b=G[id].X;
      if((b&~H).none()&&b._Find_first()==(size_t)i){ids.push_back(id);if(b.count()>=2)seen|=b;}
    }
  if(seen==H||h==1) {
    ++out[h][0];int z=0;
    for(;z<2;z++){if(!possible(ids,z,h+1))break;++out[h][z+1];}
    if(z==2&&branch(ids,h+1)){++out[h][3];z++;}
    if(z==3){sharp=true;if(extras(H,ids,h)){++out[h][4];z++;}sharp=false;}
    if(z==4&&num_print<10000){
       printf("problem %d",h);
       for(int i=H._Find_first();i<NN;i=H._Find_next(i)) printf(" %d",i);
       printf("\n");num_print++;
    }
  }
  if(h==D)return;
  while(rim.any()){
    int j=rim._Find_first();
    rim[j]=0;skip[j]=1;
    auto b=H;b[j]=1;
    visit(b,rim|(hood[j]&~skip),skip,h+1,root);
  }
}
int main(){
 assert(scanf("%d%d%d%d",&width,&dx,&dr,&D)==4&&D<=NT);
 for(auto&p:obs)assert(scanf("%d%d%d%d",&p.x,&p.y,&p.c,&p.s)==4);
 assert(sat::init()==width&&sat::no==NN);groups();prepare();
 Mask prev;
 for(int i=0;i<NN;i++){
    Mask a;a[i]=prev[i]=1;
    visit(a,hood[i]&~prev,prev,1,i);
 }
 printf("branches %lld satcalls %lld\n",bf,satcalls);
 for(int j=1;j<=D;j++)printf("k %d all %lld nontrivial %lld unresolved0 %lld unresolved1 %lld unresolved2 %lld unresolved3 %lld extensions %lld\n",j,explored[j],out[j][0],out[j][1],out[j][2],out[j][3],out[j][4],charged[j]);
}

