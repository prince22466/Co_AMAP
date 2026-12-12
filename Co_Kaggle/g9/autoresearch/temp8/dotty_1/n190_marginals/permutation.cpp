#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
struct P {double x,y,a,c,s;int group;};
using A=vector<P>;
struct Case{int id, arm, n, budget; double W; A q;};
struct Score{double cost=0,peak=0;int coll=0;};
struct Result{Score start,end;A q;int moves=0;};
double ov(const P&a,const P&b){
   double dx=b.x-a.x,dy=b.y-a.y;if(abs(dx)>=1.414214||abs(dy)>=1.414214||dx*dx+dy*dy>=2.)return 0.;
   double h=.5*(1+abs(a.c*b.c+a.s*b.s)+abs(a.c*b.s-a.s*b.c)), m=0.;
   m=max(max(abs(dx*a.c+dy*a.s),abs(dy*a.c-dx*a.s)),max(abs(dx*b.c+dy*b.s),abs(dy*b.c-dx*b.s)));
   return max(0.,h-m);
}
double energy(const P&a,const P&b){auto z=ov(a,b);return z*z;}
Score score(const A&q){
 Score r;for(size_t i=0;i<q.size();i++)for(size_t j=0;j<i;j++){
   auto v=ov(q[i],q[j]);r.cost+=v*v;r.peak=max(r.peak,v);if(v>1e-8)r.coll++;
 }return r;
}
Result one(Case spec){
 mt19937_64 rng(1551593ULL+28387ULL*spec.id);uniform_real_distribution<double> u(0,1);
 auto q=spec.q;auto N=q.size();vector<vector<int>> peers(6);
 for(int j=0;j<(int)N;j++){q[j].c=cos(q[j].a);q[j].s=sin(q[j].a);peers[q[j].group].push_back(j);}
 Result out{score(q),score(q),q,0};
 double E=out.end.cost;
 for(int k=0;k<spec.budget;k++){
  int i=rng()%N, j=i,type=rng()%10;auto a=q[i], b=q[j];
  if(type<7){
   auto &pool=peers[a.group];j=pool[rng()%pool.size()];if(i==j)continue;b=q[j];
   if(type<5){if(abs(a.y-b.y)<1e-7)continue;swap(a.y,b.y);}else{if(abs(a.x-b.x)<1e-7)continue;swap(a.x,b.x);}
  }else{
   a.a=-a.a;a.s=-a.s;
  }
  double delta=0;
  for(size_t h=0;h<N;h++){
   if((int)h==i||(int)h==j)continue;
   delta+=energy(a,q[h])-energy(q[i],q[h]);
   if(i!=j)delta+=energy(b,q[h])-energy(q[j],q[h]);
  }
  if(i!=j)delta+=energy(a,b)-energy(q[i],q[j]);
  const double T=max(0.00004,0.036*exp(-7.0*double(k)/spec.budget));
  if(delta<=0||u(rng)<exp(-delta/T)){
   q[i]=a;if(i!=j)q[j]=b;out.moves++;E+=delta;
   if(E+1e-12<out.end.cost){out.q=q;out.end=score(q);E=out.end.cost;}
  }
 }
 return out;
}
int main(int argc,char**argv){
 ifstream f(argv[1]);ofstream o(argv[2]);int m;f>>m;vector<Case> a(m);vector<Result> r(m);
 o<<setprecision(17);
 for(auto &c:a){f>>c.id>>c.arm>>c.n>>c.budget>>c.W;c.q.resize(c.n);for(auto &p:c.q)f>>p.x>>p.y>>p.a>>p.group;}
 #pragma omp parallel for schedule(dynamic,1) num_threads(2)
 for(int i=0;i<m;i++) r[i]=one(a[i]);
 for(int i=0;i<m;i++){
  auto &z=r[i];o<<a[i].id<<" "<<a[i].arm<<" "<<a[i].n<<" "<<a[i].budget<<" "<<z.moves<<" "<<z.start.cost<<" "<<z.start.peak<<" "<<z.start.coll<<" "<<z.end.cost<<" "<<z.end.peak<<" "<<z.end.coll<<"\n";
  for(auto p:z.q)o<<p.x<<" "<<p.y<<" "<<p.a<<" "<<p.group<<"\n";
 }
}
