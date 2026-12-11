#include <cmath>
#include <algorithm>
#include <numeric>
#include <vector>
#include <array>
using namespace std;
struct P {double x,y,c,s;};
static double cut(const P&a,const P&b,double dy){if(abs(dy)>.5*(abs(a.c)+abs(a.s)+abs(b.c)+abs(b.s))+1e-8)return -999;
 double r=.5*(1+abs(a.c*b.c+a.s*b.s)+abs(a.c*b.s-a.s*b.c))+1e-8,lo=-1e30,hi=1e30;
 double u[]={a.c,-a.s,b.c,-b.s},v[]={a.s,a.c,b.s,b.c};
 for(int i=0;i<4;i++){if(abs(u[i])<1e-13){if(abs(v[i]*dy)>=r)return -999;continue;}
  double a1=(-r-v[i]*dy)/u[i],b1=(r-v[i]*dy)/u[i];if(a1>b1)swap(a1,b1);lo=max(lo,a1);hi=min(hi,b1);}
 return lo<hi?hi+3e-7:-999;}
extern "C" double compact(P*p,int n){
 vector<int>ord(n);iota(ord.begin(),ord.end(),0);stable_sort(ord.begin(),ord.end(),[&](int a,int b){return p[a].x<p[b].x;});double width=0;
 for(int k=0;k<n;k++){P&b=p[ord[k]];double h=.5*(abs(b.c)+abs(b.s)),x=h+3e-7;
  for(int j=0;j<k;j++){const P&a=p[ord[j]];x=max(x,a.x+cut(a,b,b.y-a.y));}b.x=x;width=max(width,x+h);}return width;}
extern "C" double join(const P*p,int n,const P*q,int m,double lo,double stop){ // decreasing own-wall distance; q bearing already mirrored
 double w=lo;for(int i=0;i<n;++i){if(p[i].x+q[0].x+1.415<w)break;for(int j=0;j<m;++j){if(p[i].x+q[j].x+1.415<w)break;w=max(w,p[i].x+q[j].x+cut(p[i],q[j],q[j].y-p[i].y));if(w>stop)return w;}}return w;}
