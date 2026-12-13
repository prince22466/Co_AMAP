#include <bits/stdc++.h>
using namespace std;
struct V{double x,y;};
struct Shape {double x,y,a,rx,ry;V u,v;};
struct Pair{double x,y;V a[4];double h[4];};
struct Cell {double x,y,rx,ry;int level;};
double dot(V a,V b){return a.x*b.x+a.y*b.y;}
double support(Shape q,V n){return q.rx*abs(dot(q.u,n))+q.ry*abs(dot(q.v,n));}
bool contains(const Pair &p,Cell c){
 double x=c.x-p.x,y=c.y-p.y;
 if(abs(x)>c.rx+1.42||abs(y)>c.ry+1.42)return false;
 for(int k=0;k<4;k++){
   auto n=p.a[k];double d=abs(x*n.x+y*n.y)+abs(n.x)*c.rx+abs(n.y)*c.ry;
   if(d>=p.h[k]-8e-8)return false;
 }
 return true;
}
int main(int argc,char**argv){
 if(argc<2)return 1;
 ifstream f(argv[1]);int N;f>>N;
 for(int i=0;i<N;i++){
  int id,n,nb;double L;f>>id>>n>>nb>>L;
  vector<Shape> A(n);
  for(auto &q:A){
   f>>q.x>>q.y>>q.a>>q.rx>>q.ry;
   q.u={cos(q.a),sin(q.a)};q.v={-q.u.y,q.u.x};
  }
  const double PI=acos(-1.);
  int open=0,openbins=0,visits=0,deep=0;
  for(int k=0;k<nb;k++){
    double lo=k*PI/(2*nb),hi=(k+1)*PI/(2*nb),mid=.5*(lo+hi),t=.5*(hi-lo);
    double s=.5*min(cos(lo)+sin(lo),cos(hi)+sin(hi))-3e-7;
    double r=.5/(cos(t)+sin(t))-3e-7;
    Shape B{0,0,mid,r,r,{cos(mid),sin(mid)},{-sin(mid),cos(mid)}};
    vector<Pair> pairs; pairs.reserve(n);
    for(auto q:A){
      Pair p{q.x,q.y,{q.u,q.v,B.u,B.v},{0,0,0,0}};
      for(int k0=0;k0<4;k0++)p.h[k0]=support(q,p.a[k0])+support(B,p.a[k0]);
      pairs.push_back(p);
    }
    vector<Cell> work={{L/2,L/2,L/2-s,L/2-s,0}};
    int before=open;
    while(!work.empty()){
      Cell c=work.back();work.pop_back();++visits;deep=max(deep,c.level);
      bool covered=false;
      for(const auto &p:pairs) if(contains(p,c)){covered=true;break;}
      if(covered)continue;
      if(c.level>=18){++open;if(open-before>10)break;continue;}
      for(int dx:{-1,1})for(int dy:{-1,1})work.push_back({c.x+.5*dx*c.rx,c.y+.5*dy*c.ry,.5*c.rx,.5*c.ry,c.level+1});
    }
    if(open>before)++openbins;
  }
  cout<<id<<' '<<openbins<<' '<<open<<' '<<visits<<' '<<deep<<'\n';
 }
 return 0;
}
