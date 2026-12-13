#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
struct P { double x=0,y=0,a=0,c=1,s=0; };
using Vec=vector<double>;using IV=vector<long long>;
struct MC{
 bool rod;int lo,hi,K=8;double L,A;mt19937_64 g;vector<P> p,best;double bestL=1e9;long long calls=0,pairs=0,steps=0,birth=0,death=0,trans=0,rejects=0,trips=0,high_entries=0,low_entries=0,seenHi=0,visHi=0;int stage=0;vector<int> maxposes;
 MC(bool r,long long seed):rod(r),lo(r?2:18),hi(r?7:26),L(r?8.5:5.81),A(r?L:L*L),g(seed){
  if(rod){p={mk(1),mk(4.5)};}else{double step=(L-1-.12)/4;for(int i=0;i<5;i++)for(int j=0;j<5;j++)p.push_back(mk(.56+i*step+.016*noise(),.56+j*step+.016*noise(),0));}
  assert(audit());
 }
 double U(){return generate_canonical<double,53>(g);} double noise(){return 2*U()-1;}
 int pick(int n){return min(n-1,int(U()*n));}
 P mk(double x,double y=0,double a=0){if(rod)return{x,0,0,1,0};a=remainder(a,M_PI/2);return{x,y,a,cos(a),sin(a)};}
 P rnd(){if(rod)return mk(L*U());double x=L*U(),y=L*U(),a=M_PI/2*U();return mk(x,y,a);}
 bool ok(P t,int skip,bool charge){
  if(charge)calls++;
  if(rod){if(t.x<.5||t.x>L-.5)return false;for(int i=0;i<int(p.size());i++)if(i!=skip){if(charge)pairs++;if(abs(t.x-p[i].x)<1)return false;}return true;}
  constexpr double E=4e-8;double h=.5*(abs(t.c)+abs(t.s))+E;if(min(min(t.x,t.y),min(L-t.x,L-t.y))<h)return false;
  for(int i=0;i<int(p.size());i++)if(i!=skip){auto u=p[i];if(charge)pairs++;double x=t.x-u.x,y=t.y-u.y;if(x*x+y*y>2.000001)continue;
   double d=.5*(1+abs(t.c*u.c+t.s*u.s)+abs(t.c*u.s-t.s*u.c))+E;
   if(abs(t.c*x+t.s*y)<d&&abs(-t.s*x+t.c*y)<d&&abs(u.c*x+u.s*y)<d&&abs(-u.s*x+u.c*y)<d)return false;}
  return true;
 }
 bool audit(){for(int i=0;i<int(p.size());i++)if(!ok(p[i],i,false))return false;return true;}
 void nullq(){(void)ok(p[0],0,true);}
 double extent(){double a=1e9,b=-1e9,c=1e9,d=-1e9;for(auto u:p){double h=rod?.5:.5*(abs(u.c)+abs(u.s));a=min(a,u.x-h);b=max(b,u.x+h);c=min(c,u.y-h);d=max(d,u.y+h);}return rod?b-a:max(b-a,d-c);}
 void visit(int old){
  int n=p.size();if(n==lo){if(old!=lo)low_entries++;if(stage==2)trips++;stage=1;}
  if(n==hi){visHi++;if(old!=hi){high_entries++;if(stage==1)stage=2;}double h=extent();if(h<bestL){assert(audit());bestL=h;best=p;}}
 }
 void step(const Vec&w,string arm,long long left){
  int n=p.size();double u=U();int old=n;
  if(u<.12){
   if(n==hi)nullq();else{
    int k=min((long long)K,left);P choice;int count=0;for(int i=0;i<k;i++){auto t=rnd();if(ok(t,-1,true)){count++;if(U()*count<1)choice=t;}}
    if(count && (arm=="greedy"||log(U())<log(A/(n+1)*double(count)/k)+w[n+1]-w[n])){p.push_back(choice);birth++;}}
  }else if(u<.24){
   if(n==lo||arm=="greedy")nullq();else{
    int idx=pick(n),k=min((long long)(K-1),left)+1;int count=1;for(int i=1;i<k;i++)if(ok(rnd(),idx,true))count++;
    if(log(U())<log(n/A*double(k)/count)+w[n-1]-w[n]){p[idx]=p.back();p.pop_back();death++;}}
  }else{
   int idx=pick(n);auto t=p[idx];P z;double scale=U();
   if(scale>.88)z=rnd();else{
    double dx=scale<.33?.07:scale<.66?.27:.78,da=scale<.33?.07:scale<.66?.20:.56;
    double x=t.x+dx*noise();if(rod)z=mk(x);else{double y=t.y+dx*noise(),a=t.a+da*noise();z=mk(x,y,a);}}
   if(ok(z,idx,true)){p[idx]=z;trans++;}}
  steps++;visit(old);
 }
};
int main(int argc,char**argv){
 // mc rod|square train|flat|fixed|greedy seed trial_call_budget path_to_weights output_stem
 assert(argc==7);bool r=string(argv[1])=="rod";string arm=argv[2],wp=argv[5],out=argv[6];long long seed=stoll(argv[3]),budget=stoll(argv[4]);MC m(r,seed);Vec w(m.hi+1,0);IV hist(m.hi+1,0),seg=hist;double f=1;int epochs=0;bool train=arm=="train";ofstream tr;
 if(train)tr.open(out+".epochs");else {ifstream in(wp);for(int i=m.lo;i<=m.hi;i++)in>>w[i];assert(!in.fail());if(arm=="fixed"){double slope=(w[m.hi]-w[m.lo])/(m.hi-m.lo);for(int i=m.lo;i<=m.hi;i++)w[i]=slope*(i-m.lo);}}
 m.visit(-1);
 while(m.calls<budget){
  if(budget-m.calls<m.K){while(m.calls<budget)m.nullq();break;}
  m.step(w,arm,budget-m.calls);int n=m.p.size();hist[n]++;if(train){seg[n]++;w[n]-=f;
   if(m.steps%4000==0){double avg=0;for(int i=m.lo;i<=m.hi;i++)avg+=seg[i];avg/=m.hi-m.lo+1;
    if(*min_element(seg.begin()+m.lo,seg.end())>=.70*avg && f>1./4096){f*=.5;epochs++;tr<<m.calls<<" "<<f<<" "<<m.trips<<"\n";fill(seg.begin(),seg.end(),0);}
    // Keep magnitude bounded without changing any log weight ratios.
    double base=w[m.lo];for(int i=m.lo;i<=m.hi;i++)w[i]-=base;
   }}
  if(m.steps%20000==0)assert(m.audit());
 }
 assert(m.audit());if(train){ofstream o(wp);o<<setprecision(17);for(int i=m.lo;i<=m.hi;i++)o<<w[i]-w[m.lo]<<" ";o<<"\n";}
 ofstream q(out+".txt");q<<setprecision(17)<<m.calls<<" "<<m.pairs<<" "<<m.steps<<" "<<m.trips<<" "<<m.low_entries<<" "<<m.high_entries<<" "<<m.birth<<" "<<m.death<<" "<<m.trans<<" "<<m.bestL<<" "<<epochs<<"\n";
 for(int i=m.lo;i<=m.hi;i++){q<<hist[i]<<" ";}q<<"\n";
 if(!m.best.empty()){ofstream o(out+".poses");o<<setprecision(17);for(auto p:m.best)o<<p.x<<" "<<p.y<<" "<<p.a<<"\n";}
}
