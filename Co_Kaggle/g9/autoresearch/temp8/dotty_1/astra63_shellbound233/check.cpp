#include <algorithm>
#include <vector>
#include <array>
#include <cassert>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <string>
using std::vector;
using I=int64_t;
struct Ang {I c,s,q;};
struct Site {I x,y;int a;};
struct R {I l,h;};
struct State{R x; int a; vector<R> y;};
struct Line{I c,s,d;};
using Pair=std::array<Line,4>;
constexpr I M=10000000, INF=30*M;
I down(I n,I d){assert(d>0);return n/d-(n%d<0);}
I up(I n,I d){return -down(-n,d);}
vector<Ang> A;
vector<Site> P;
vector<vector<Pair>> F;
I offset(Ang a,Ang b){
  I p=std::abs(a.c*b.c+a.s*b.s)+std::abs(a.c*b.s-a.s*b.c);
  I q=p/M;
  return ((a.q*M+b.q*q)/2/M-80)*M;
}
Pair make(Ang a,Ang b){
  auto u=[](I c,I s,I d){if(s<0)return Line{-c,-s,d};return Line{c,s,d};};
  I r=offset(a,b),t=offset(b,a);
  return {u(a.c,a.s,r),u(-a.s,a.c,r),u(b.c,b.s,t),u(-b.s,b.c,t)};
}
R red(R x,const Pair &T){
  I l=-INF,h=INF;
  for(auto e:T){
    I a=x.l*e.c,b=x.h*e.c;if(a>b)std::swap(a,b);
    if(!e.s){if(a<=-e.d||b>=e.d)return {1,0};}
    else{
      l=std::max(l,up(-e.d-a,e.s));
      h=std::min(h,down(e.d-b,e.s));
      if(l>=h)return {1,0};
    }
  }
  return {l,h};
}
I cost(const State &a,const State &b){
  I l=b.x.l-a.x.h,h=b.x.h-a.x.l,cost=INF;
  for(auto e:F[a.a][b.a]){
    I a=l*e.c,b=h*e.c;if(a>b)std::swap(a,b);
    if(a<=-e.d||b>=e.d)return 0;
    if(e.s)cost=std::min(cost,(e.d-b)/e.s);
  }
  return cost;
}
vector<State> states;
I T,slab;
int menu,parts;
void slice(R x,int a){
  I w=T-(A[a].c*A[a].q)/M+8;
  I m=std::max({x.l,-x.h,I(0)});
  I lo=m-w,hi=std::min(w-m,x.h);
  if(parts==4)lo=std::max(lo,-x.h);
  if(lo>hi)return;
  vector<R> forb;
  for(auto p:P){
    if(p.x<x.l-2*M||p.x>x.h+2*M||p.y<lo-2*M||p.y>hi+2*M)continue;
    R d=red({x.l-p.x,x.h-p.x},F[a][p.a]);
    d.l+=p.y;d.h+=p.y;
    if(d.l<lo&&d.h>hi)return;
    if(d.l<d.h&&d.h>lo&&d.l<hi)forb.push_back(d);
  }
  std::sort(forb.begin(),forb.end(),[](R x,R y){return x.l<y.l;});
  vector<R> yes;
  for(auto f:forb){
    if(f.l>=lo)yes.push_back({lo,std::min(hi,f.l)});
    lo=std::max(lo,f.h);
    if(lo>hi)break;
  }
  if(lo<=hi)yes.push_back({lo,hi});
  if(!yes.empty())states.push_back({x,a,yes});
}
int main(){
  int n,m;assert(std::scanf("%d%d%d%ld%ld%d",&n,&menu,&m,&T,&slab,&parts)==6);
  for(int i=0;i<n;i++){Ang a;assert(std::scanf("%ld%ld%ld",&a.c,&a.s,&a.q)==3);A.push_back(a);}
  for(int i=0;i<m;i++){Site p;assert(std::scanf("%ld%ld%d",&p.x,&p.y,&p.a)==3);P.push_back(p);}
  for(auto a:A){
    vector<Pair> row;for(auto b:A)row.push_back(make(a,b));F.push_back(row);
  }
  for(int a=0;a<menu;a++){
    int ne=states.size();
    for(I i=-12*M;i<12*M;){
      I w=slab;
      if(i<43000000||i>63000000)w=1000000;
      else if((i>=49600000&&i<50300000)||(i>=61600000&&i<62300000))w=slab/20;
      else if(i<49600000)w=100000;
      slice({i,i+w},a);i+=w;
    }
    if(ne==int(states.size()))continue;
    I ymin=INF,ymax=-INF;for(int j=ne;j<(int)states.size();j++){
      ymin=std::min(ymin,states[j].y.front().l);
      ymax=std::max(ymax,states[j].y.back().h);
    }
    printf("A %d %d %ld %ld %ld %ld\n",a,int(states.size())-ne,states[ne].x.l,states.back().x.h,ymin,ymax);
  }
  int N=states.size();
  if(N>18500)return 5;
  vector<int> G(N*N);
  I mn=INF;
  for(int j=0;j<N;j++)for(int i=0;i<N;i++){I g=cost(states[i],states[j]);G[j*N+i]=int(g);mn=std::min(mn,g);}
  printf("N %d %ld\n",N,mn);
  vector<int> v;
  for(auto &s:states)v.push_back(s.y.front().l);
  for(int k=1;k<=20;k++){
    int cnt=0;I z=INF;
    for(I t:v)if(t<INF){cnt++;z=std::min(t,z);}
    printf("P %d %d %ld\n",k,cnt,z);
    if(k==15&&cnt>0){
      I diff=-INF,ls=INF,hx=-INF,ly=INF,hy=-INF;
      for(int j=0;j<N;j++)if(v[j]<INF){auto &s=states[j];diff=std::max(diff,s.x.h-v[j]);ls=std::min(ls,s.x.l);hx=std::max(hx,s.x.h);ly=std::min(ly,I(v[j]));hy=std::max(hy,s.y.back().h);}
      printf("D %ld %ld %ld %ld %ld\n",diff,ls,hx,ly,hy);
      // Across X=Y, reflection through the diagonal reverses the second bearing modulo pi/2.
      // Independently bound both terminal rectangles, preserving the transverse state.
      I total=0,live=0,worst=-100*M*M;
      for(int i=0;i<N;i++)if(v[i]<INF)for(int j=0;j<N;j++)if(v[j]<INF){
        auto &a=states[i],&b=states[j];
        R dx={a.x.l-b.y.back().h,a.x.h-v[j]},dy={v[i]-b.x.h,a.y.back().h-b.x.l};
        I g=-100*M*M;
        for(auto e:F[a.a][b.a^1]){
          I x=dx.l*e.c,y=dx.h*e.c;
          g=std::max({g,-std::min(x,y)-dy.l*e.s-e.d,std::max(x,y)+dy.h*e.s-e.d});
        }
        total++;if(g>=0)live++;worst=std::max(worst,g);
      }
      printf("T %ld %ld %ld\n",total,live,worst);
      if(parts==4&&live==0){
        vector<int> t=v;
        for(int z=1;z<=4;z++){
          vector<int> first(N,INF);
          for(int j=0;j<N;j++){
            auto &b=states[j];I lo=b.y.front().l,cur=INF;
            for(int i=0;i<N&&cur>lo;i++)if(t[i]<INF){
              auto &a=states[i];
              // p_i minus R_90(p_j) = (X_i+Y_j,Y_i-X_j). R_90 preserves square angle.
              for(auto e:F[a.a][b.a]){
                if(e.c<0){e.c=-e.c;e.s=-e.s;}
                I u=(t[i]-b.x.h)*e.s,w=(a.y.back().h-b.x.l)*e.s;
                if(u>w)std::swap(u,w);
                if((a.x.l+lo)*e.c+u<=-e.d){cur=lo;break;}
                if(e.c)cur=std::min(cur,down(e.d-w,e.c)-a.x.h);
                else if(w>=e.d){cur=lo;break;}
              }
            }
            for(auto r:b.y)if(cur<=r.h){first[j]=std::max(cur,r.l);break;}
          }
          t.swap(first);
          printf("B %d %d\n",z,*std::min_element(t.begin(),t.end()));
          for(int r=2;r<=15;r++){
            vector<int> a(N,INF);
            for(int j=0;j<N;j++){
              int cur=INF;
              for(int i=0;i<N;i++)cur=std::min(cur,t[i]+G[j*N+i]);
              for(auto b:states[j].y)if(cur<=b.h){a[j]=std::max(I(cur),b.l);break;}
            }
            if(r==15)printf("C %d %d %d\n",z,*std::min_element(t.begin(),t.end()),*std::min_element(a.begin(),a.end()));
            else t.swap(a);
          }
        }
      }
    }
    if(cnt==0)return 0;
    vector<int> a(N,INF);
    for(int j=0;j<N;j++){
      int cur=INF;
      for(int i=0;i<N;i++)cur=std::min(cur,v[i]+G[j*N+i]);
      for(auto b:states[j].y)if(cur<=b.h){a[j]=std::max(I(cur),b.l);break;}
    }
    v.swap(a);
  }
  return 3;
}
