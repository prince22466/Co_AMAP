// Replica exchange on normalized square poses with physically symmetric proposals.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>
#include <string>
using namespace std;
constexpr double PI=3.1415926535897932384626433832795;
using RNG=mt19937_64;
struct Pose{ double x,y,t; };
struct XY{ double x,y,c,s,wall; };
struct Arc{ double value; uint64_t sig; int bath,step; vector<Pose> p; };
struct State{ vector<Pose> p; double f; int walker; };
struct Count{ int local=0, collective=0; };
constexpr int R=6,K=18;
constexpr double E[6]={0.,.027,.065,.114,.184,.290};
constexpr double B[6]={5000.,1800.,680.,260.,110.,45.};
double uni(RNG &r){return generate_canonical<double,53>(r);}
double gaussian(RNG &r){return normal_distribution<double>(0,1)(r);}
double wrap(double a){return remainder(a,PI/2);}
double sq(double x){return x*x;}
double gap(XY a, XY b){
  double dx=b.x-a.x,dy=b.y-a.y;if(dx*dx+dy*dy>2.05) return .1;
  double C=fabs(a.c*b.c+a.s*b.s),S=fabs(a.c*b.s-a.s*b.c);
  double proj=max(max(fabs(dx*a.c+dy*a.s),fabs(-dx*a.s+dy*a.c)),
                  max(fabs(dx*b.c+dy*b.s),fabs(-dx*b.s+dy*b.c)));
  return proj-.5*(1+C+S);
}
double energy(const vector<Pose>&x, double L, uint64_t *sig=nullptr){
  constexpr double pad=2e-8;vector<XY> g;g.reserve(x.size());double f=0.;
  for(Pose p:x){
    double c=cos(p.t),s=sin(p.t),w=.5*(fabs(c)+fabs(s));
    XY z={p.x*L,p.y*L,c,s,w};
    f+=sq(max(0.,w+pad-z.x))+sq(max(0.,w+pad-z.y))+sq(max(0.,w+pad+z.x-L))+sq(max(0.,w+pad+z.y-L));
    g.push_back(z);
  }
  for(size_t i=0;i<g.size();++i)for(size_t j=0;j<i;++j)f+=sq(max(0.,pad-gap(g[i],g[j])));
  if(sig){
    sort(g.begin(),g.end(),[](auto a,auto b){return a.x<b.x||(a.x==b.x&&a.y<b.y);});
    uint64_t h=1469598103934665603ULL;
    for(size_t i=0;i<g.size();++i){
      size_t id=i+1;if(min(g[i].x,L-g[i].x)-g[i].wall<.1) h=(h^(353*id))*1099511628211ULL;
      if(min(g[i].y,L-g[i].y)-g[i].wall<.1) h=(h^(701*id))*1099511628211ULL;
      for(size_t j=0;j<i;++j)if(gap(g[i],g[j])<.055)h=(h^(37*i+j+1))*1099511628211ULL;
    }
    *sig=h;
  }
  return f;
}
vector<Pose> init(int n,int family,RNG&r){
  vector<Pose> p;
  if(family%3==0){
    int q=ceil(sqrt(n));vector<int> idx; for(int i=0;i<q*q;i++)idx.push_back(i);shuffle(idx.begin(),idx.end(),r);
    for(int k=0;k<n;k++){int i=idx[k];p.push_back({(i%q+.5)/q+.024*gaussian(r),(i/q+.5)/q+.024*gaussian(r),wrap(.105*gaussian(r))});}
  }else if(family%3==1){
    for(int k=0;k<n;k++){
      double xx=.5,yy=.5,best=-1.;
      for(int j=0;j<320;j++){
        double x=.10+.80*uni(r),y=.10+.80*uni(r);
        double g=min(min(x,1.-x),min(y,1.-y))*1.6;
        for(auto q:p)g=min(g,hypot(x-q.x,y-q.y));
        if(g>best){best=g;xx=x;yy=y;}
      }
      p.push_back({xx,yy,wrap((uni(r)-.5)*PI/2.)});
    }
  }else{
    double phase=2*PI*uni(r);
    for(int k=0;k<n;k++){
      double t=(2.399963229728653*k)+phase;
      double l=.43*sqrt((k+.45)/n);
      p.push_back({.5+l*cos(t),.5+l*sin(t),wrap(t+.13*gaussian(r))});
    }
  }
  return p;
}
void add(vector<Arc> &cache,const State&s,double gate,int bath,int step){
  uint64_t id;double f=energy(s.p,gate,&id);
  if(cache.size()>=K&&cache.back().value<f)return;
  auto it=find_if(cache.begin(),cache.end(),[&](Arc a){return a.sig==id;});
  if(it!=cache.end()){if(it->value<=f)return;cache.erase(it);}
  cache.push_back({f,id,bath,step,s.p});
  sort(cache.begin(),cache.end(),[](Arc a,Arc b){
    return a.value<b.value||(a.value==b.value&&a.sig<b.sig);
  });
  if(cache.size()>K) cache.pop_back();
}
bool yes(double f,RNG&r){return f>=0.||log(max(1e-300,uni(r)))<f;}
int main(int argc,char**argv){
  if(argc!=7)return 2;
  int n=stoi(argv[1]);double gate=stod(argv[2]);int seed=stoi(argv[3]),swap=stoi(argv[4]),steps=stoi(argv[5]);string dst=argv[6];
  RNG star(845231+341*seed+n),swaprng(85947763+seed);
  array<RNG,R> r;
  array<State,R> q;array<Count,R> cnt{};
  auto base=init(n,seed,star);
  for(int j=0;j<R;j++){ r[j]=RNG(9765231+74451*seed+7919*j);q[j]={base,energy(base,gate+E[j]),j}; }
  vector<Arc> arcs;
  int tries[R-1]={};int successes[R-1]={};int swaps=0,hot_to_cold=0,cold_to_hot=0;
  bool visited_cold[R]={};bool visited_warm[R]={};visited_cold[0]=true;visited_warm[R-1]=true;
  for(int j=0;j<R;j++)add(arcs,q[j],gate,j,0);
  for(int step=1;step<=steps;step++){
    for(int j=0;j<R;j++){
      double L=gate+E[j],b=B[j];double mag=(.030+.011*j)/L,tmag=.075+j*.022;
      for(int k=0;k<n+2;k++){
        vector<Pose> p=q[j].p;
        if(k<n||swap==2){
          int a=(int)(uni(r[j])*n);
          p[a].x+=mag*gaussian(r[j]);p[a].y+=mag*gaussian(r[j]);p[a].t=wrap(p[a].t+tmag*gaussian(r[j]));
        }else{
          // Symmetric, volume-preserving global shear Fourier proposal:
          // the transverse coordinate does not change, so -amp is the exact inverse.
          bool X=(uni(r[j])<.5);
          double f=uni(r[j])<.6?1.:2., ph=2.*PI*uni(r[j]);
          double a=(.043+.018*j)*gaussian(r[j]); 
          for(auto & w:p){
            double z=f*2*PI*(X?w.y:w.x)+ph;
            if(X)w.x+=a*sin(z)/L;else w.y+=a*sin(z)/L;
            w.t=wrap(w.t+(.72*a)*cos(z));
          }
        }
        double f=energy(p,L);
        if(yes(b*(q[j].f-f),r[j])){
          q[j].p.swap(p);q[j].f=f;
          if(k<n)cnt[j].local++;else cnt[j].collective++;
        }
      }
    }
    if(step%5==0){
      int flip=(step/5)%2;
      for(int j=flip;j<R-1;j+=2){
        tries[j]++;
        // Always consume dedicated random draw in both arms without changing move streams.
        double seed_other=uni(swaprng);
        double a=energy(q[j+1].p,gate+E[j]), b=energy(q[j].p,gate+E[j+1]);
        double z=B[j]*(q[j].f-a)+B[j+1]*(q[j+1].f-b);
        if(swap==1&&(z>=0.||log(max(1e-300,seed_other))<z)){
          std::swap(q[j],q[j+1]);q[j].f=a;q[j+1].f=b;successes[j]++;swaps++;
        }
      }
      int warm=q[R-1].walker,cold=q[0].walker;
      if(visited_cold[warm]&&!visited_warm[warm])cold_to_hot++;
      if(visited_warm[cold]&&!visited_cold[cold])hot_to_cold++;
      visited_warm[warm]=true;visited_cold[cold]=true;
    }
    if(step%8==0||step==steps)for(int j=0;j<R;j++)add(arcs,q[j],gate,j,step);
  }
  ofstream o(dst);o<<setprecision(17);
  o<<swaps<<" "<<hot_to_cold<<" "<<cold_to_hot<<"\n";
  for(int j=0;j<R-1;j++)o<<tries[j]<<" "<<successes[j]<<" ";o<<"\n";
  for(int j=0;j<R;j++)o<<cnt[j].local<<" "<<cnt[j].collective<<" ";o<<"\n";
  for(auto &z:arcs){
    o<<z.value<<" "<<z.sig<<" "<<z.bath<<" "<<z.step<<"\n";
    for(auto p:z.p)o<<p.x<<" "<<p.y<<" "<<p.t<<"\n";
  }
}
