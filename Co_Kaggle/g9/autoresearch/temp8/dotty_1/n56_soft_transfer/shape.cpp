#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <fstream>
#include <string>
#include <vector>
#include <omp.h>
using namespace std;
constexpr int N=56, C=25000, M=75000, S=15000, T=C+M+S;
constexpr double pi=3.14159265358979323846264338327950;
struct xy {
 double x=0,y=0;
 xy operator+(xy b)const{return {x+b.x,y+b.y};}
 xy operator-(xy b)const{return {x-b.x,y-b.y};}
 xy operator*(double k)const{return {x*k,y*k};}
 xy& operator+=(xy b){x+=b.x;y+=b.y;return *this;}
 double dot(xy b)const{return x*b.x+y*b.y;}
 xy perp()const{return {-y,x};}
};
struct Pose{xy p;double t=0;};
using Set=array<Pose,N>;
struct G{Set p{};double l=0,e=0;long long near=0;};
struct Frame{array<xy,N> u,v;array<array<xy,4>,N> c;};
double sign(double a){return (a>0)-(a<0);}
Frame fill(const Set&P,double a){
 Frame F;
 for(int i=0;i<N;i++){
  xy u={cos(P[i].t),sin(P[i].t)}, v=u.perp();
  F.u[i]=u;F.v[i]=v;
  F.c[i]={ (u+v)*a,(u-v)*a,(v-u)*a,(u+v)*(-a)};
 }
 return F;
}
xy projbox(xy a,xy u,xy v,double h){
 const double s=clamp(a.dot(u),-h,h), t=clamp(a.dot(v),-h,h);
 return u*s+v*t;
}
struct SD{double d;xy normal;double ai,aj;};
SD pairgap(const Set&P,const Frame&F,double a,int i,int j){
 xy d=P[j].p-P[i].p,ui=F.u[i],vi=F.v[i],uj=F.u[j],vj=F.v[j];
 double c=ui.dot(uj),s=vi.dot(uj),hs=a*(1+abs(c)+abs(s)),dh=a*(-s*sign(c)+c*sign(s));
 array<xy,4> ww={ui,vi,uj,vj};
 int k=0;
 double h0=d.dot(ww[0]), p0=abs(h0);
 for(int q=1;q<4;q++){
  const double h=d.dot(ww[q]), x=abs(h);
  if(x>p0){p0=x;h0=h;k=q;}
 }
 xy n0=ww[k]*sign(h0);
 double q0=d.dot(n0.perp());
 SD penetration={p0-hs,n0,dh+(k<2?q0:0),-dh+(k>=2?q0:0)};
 double best=1e200;xy a0,b0;
 // Compute all nearest primitives in all arms, even if the core SAT feature wins.
 for(int p=0;p<4;p++){
  xy c0=F.c[i][p],b=projbox(c0-d,uj,vj,a),delta=d+b-c0;
  double z=delta.dot(delta);
  if(z<best){best=z;a0=c0;b0=b;}
  xy c1=F.c[j][p],h=projbox(d+c1,ui,vi,a),second=d+c1-h;
  z=second.dot(second);
  if(z<best){best=z;a0=h;b0=c1;}
 }
 double dd=sqrt(max(1e-40,best));xy n=(d+b0-a0)*(1.0/dd);
 SD separated={dd,n,-n.dot(a0.perp()),n.dot(b0.perp())};
 return penetration.d>0?separated:penetration;
}
G calc(const Set&P,double L,double tau,double gamma,bool exhaustive=false){
 G G0;
 const double a=.5*gamma*(1-tau), r=.5*gamma*tau;
 Frame F=fill(P,a);
 for(int i=0;i<N;i++){
  double c=F.u[i].x,s=F.u[i].y,h=a*(abs(c)+abs(s))+r, dh=a*(-s*sign(c)+c*sign(s));
  double x=P[i].p.x,y=P[i].p.y;
  double gx=max(0.0,abs(x)+h-L/2),gy=max(0.0,abs(y)+h-L/2);
  G0.p[i].p={2*gx*sign(x),2*gy*sign(y)};
  G0.p[i].t=2*(gx+gy)*dh;
  G0.e+=gx*gx+gy*gy;G0.l-=gx+gy;
  for(int j=0;j<i;j++){
   xy delta=P[i].p-P[j].p;
   if(!exhaustive&&delta.dot(delta)>2.+1e-12)continue;
   G0.near++;
   SD a0=pairgap(P,F,a,j,i);
   double q=max(0.0,2*r-a0.d);
   G0.e+=q*q;
   double v=-2*q;
   xy p=a0.normal*v;
   G0.p[j].p+=p*(-1);G0.p[i].p+=p;
   G0.p[j].t+=v*a0.ai;G0.p[i].t+=v*a0.aj;
  }
 }
 return G0;
}
double clockcpu(){
 timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
 return double(t.tv_sec)+double(t.tv_nsec)*1e-9;
}
struct Snap{Set p;double l,tau,gamma;int step;};
struct Result{vector<Snap> log;double cpu=0;long long near=0;};
Result one(int sd,int arm){
 std::mt19937_64 eng(sd);
 uniform_real_distribution<double> uni(0.,1.);
 normal_distribution<double> norm(0.,1.);
 Set P{},V{};
 double l=sqrt(3.2*N),vl=0;
 auto pos=[&](){return xy{(uni(eng)-.5)*l*.88,(uni(eng)-.5)*l*.88};};
 bool disk=(sd-5602501)%2;
 for(int i=0;i<N;i++){
  xy q=pos();
  if(disk&&i){
   double best=-1;xy first=q;
   for(int j=0;j<36;j++){
    xy y=j?pos():first, d=y-P[0].p;
    double near=d.dot(d);
    for(int k=1;k<i;k++){xy e=y-P[k].p;near=min(near,e.dot(e));}
    if(near>best){best=near;q=y;}
   }
  }
  P[i]={q,(uni(eng)-.5)*pi*.5};
 }
 Result res; double start=clockcpu();
 res.log.push_back({P,l,arm==0?1.:0.,arm==2?sqrt(pi/4):1.,0});
 const vector<int> saveat={C,C+M/4,C+M/2,C+(3*M)/4,C+M,T};
 for(int t=0;t<T;t++){
  double u=t<C?0.:((t>=C+M)?1.:double(t-C)/M), ref=1-u;
  double tau=arm==0?ref:0., gamma=arm==2?sqrt(1-(1-pi/4)*ref*ref):1.;
  double noise=8*(t<C?.015*(1.-double(t)/C):((t<C+M)?.004*(1-u):0.));
  double mu=.16*(t<C?3.:(t<C+M?1.:pow(1e-4,double(t-C-M)/S)));
  auto G0=calc(P,l,tau,gamma);
  res.near+=G0.near;
  for(int j=0;j<N;j++){
   V[j].p=V[j].p*.85+G0.p[j].p*(-.04);
   double m=sqrt(V[j].p.dot(V[j].p));
   if(m>.03)V[j].p=V[j].p*(.03/m);
   V[j].t=clamp(.85*V[j].t-.04*G0.p[j].t,-.03,.03);
   double x=norm(eng),y=norm(eng),z=norm(eng);
   P[j].p+=V[j].p+xy{x*noise,y*noise};
   P[j].t=remainder(P[j].t+V[j].t+1.5*noise*z,pi/2);
  }
  vl=.85*vl-.02*(G0.l+mu);
  l=clamp(l+vl,1.0,14.0);
  if(find(saveat.begin(),saveat.end(),t+1)!=saveat.end()){
   const double q=(t+1==C+M||t+1==T)?0.:tau;
   const double d=(t+1==C+M||t+1==T)?1.:gamma;
   res.log.push_back({P,l,q,d,t+1});
  }
 }
 res.cpu=clockcpu()-start;
 return res;
}
double check(){
 mt19937_64 eng(20261212);uniform_real_distribution<double> u(-2,2);
 double maxerr=0.;
 for(int k=0;k<200;k++){
  Set p,z;
  for(int i=0;i<N;i++){p[i]={{u(eng),u(eng)},u(eng)};z[i]={{u(eng),u(eng)},u(eng)};}
  double tau=(u(eng)+2)*.24, gamma=.9+(u(eng)+2)*.025,l=3.8,dl=.02, eps=2.5e-7;
  auto g=calc(p,l,tau,gamma),full=calc(p,l,tau,gamma,true);
  if(g.e!=full.e||g.l!=full.l)return 1e9;
  for(int j=0;j<N;j++)if(g.p[j].p.x!=full.p[j].p.x||g.p[j].p.y!=full.p[j].p.y||g.p[j].t!=full.p[j].t)return 1e9;
  Set a=p,b=p;double expected=g.l*dl;
  for(int i=0;i<N;i++){
   a[i].p+=z[i].p*eps;b[i].p+=z[i].p*(-eps);a[i].t+=z[i].t*eps;b[i].t-=z[i].t*eps;
   expected+=g.p[i].p.dot(z[i].p)+g.p[i].t*z[i].t;
  }
  const double obs=(calc(a,l+eps*dl,tau,gamma).e-calc(b,l-eps*dl,tau,gamma).e)/(2*eps);
  maxerr=max(maxerr,abs(obs-expected));
 }
 return maxerr;
}
int main(int argc,char** argv){
 cout<<setprecision(17);
 if(argc==2&&string(argv[1])=="--check"){
  double e=check();cout<<e<<"\n";return e>1.e-6;
 }
 if(argc!=3)return 5;
 const int offset=atoi(argv[1]),num=atoi(argv[2]);
 if(offset<0||num<1||num>4||offset+num>20)return 6;
 vector<Result> A(num*3);
 #pragma omp parallel for schedule(static) num_threads(2)
 for(int i=0;i<num*3;i++)A[i]=one(5602501+offset+i/3,i%3);
 for(int i=0;i<int(A.size());i++){
  cout<<"RUN "<<offset+i/3<<" "<<i%3<<" "<<A[i].cpu<<" "<<A[i].near<<"\n";
  for(auto &t:A[i].log){
   cout<<"STEP "<<t.step<<" "<<t.tau<<" "<<t.gamma<<" "<<t.l;
   for(auto &p:t.p)cout<<" "<<p.p.x<<" "<<p.p.y<<" "<<p.t;
   cout<<"\n";
  }
 }
}
