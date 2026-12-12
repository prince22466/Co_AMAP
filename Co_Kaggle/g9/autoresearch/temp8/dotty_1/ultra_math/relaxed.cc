// Enumerate four-phase quadrant cores against four-phase corner arms; maximum independent orbit set via bipartite matching.
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
static double slack=0.;
extern "C" void set_slack(double e){slack=e;}
using P=std::array<double,2>;
static P rot(P p){return {-p[1],p[0]};}
static bool augment(int a,const std::vector<std::vector<int>>&adj,std::vector<int>&m,std::vector<int>&seen,int mark){
 for(int b:adj[a])if(seen[b]!=mark){seen[b]=mark;if(m[b]<0||augment(m[b],adj,m,seen,mark)){m[b]=a;return true;}}
 return false;
}
extern "C" int core(double L,double theta,double t,int*recipe){
 std::vector<P>A,B;std::vector<int> ak,bk; double c=cos(theta),s=sin(theta),h=.5*(fabs(c)+fabs(s));
 double d=std::fmod(L/2.-.5,1.);if(d<0)d++;
 for(int i=0;L/2.-.5-i>-1e-10;i++)for(int j=0;L/2.-.5-j>-1e-10;j++){
   double x=L/2.-.5-i,y=L/2.-.5-j;
   if(d<.5-1e-10&&x<.5-1e-10)continue;
   A.push_back({x,y});ak.push_back(64*i+j);
 }
 for(int i=0;i<int(L);i++)for(int j=0;j<int(L);j++){
   double u=t+i,v=1.-t+j;P p={c*u-s*v,s*u+c*v};
   if(std::max(fabs(p[0]),fabs(p[1]))+h>L/2.+1e-10+slack)continue;
   B.push_back(p);bk.push_back(64*i+j);
 }
 std::vector<std::vector<int>>adj(A.size());double lim=.5+h-slack;
 for(int i=0;i<int(A.size());i++)for(int j=0;j<int(B.size());j++){
  P p=B[j];bool bad=false;
  for(int k=0;k<4&&!bad;k++,p=rot(p)){
    double x=p[0]-A[i][0],y=p[1]-A[i][1];
    if(fabs(x)<lim-1e-10&&fabs(y)<lim-1e-10&&fabs(c*x+s*y)<lim-1e-10&&fabs(-s*x+c*y)<lim-1e-10)bad=true;
  }
  if(bad)adj[i].push_back(j);
 }
 std::vector<int> match(B.size(),-1),seen(B.size(),-1);
 int n=0;for(int a=0;a<int(A.size());a++)if(augment(a,adj,match,seen,a))n++;
 int count=int(A.size()+B.size())-n;
 if(!recipe)return 4*count;
 std::vector<int> left(A.size(),-1),za(A.size()),zb(B.size()),front;
 for(int j=0;j<int(B.size());j++)if(match[j]>=0)left[match[j]]=j;
 for(int i=0;i<int(A.size());i++)if(left[i]<0){za[i]=1;front.push_back(i);}
 while(!front.empty()){
    int i=front.back();front.pop_back();
    for(int j:adj[i])if(j!=left[i]&&!zb[j]){
      zb[j]=1;int k=match[j];if(k>=0&&!za[k]){za[k]=1;front.push_back(k);}
    }
 }
 int idx=0;for(int i=0;i<int(A.size());i++)if(za[i])recipe[idx++]=1+ak[i];
 for(int j=0;j<int(B.size());j++)if(!zb[j])recipe[idx++]=-(1+bk[j]);
 if(idx!=count)return -1;
 return 4*count;
}

// All values t where any point enters/leaves box or any cross-layer pair enters/leaves overlap.
static bool clip(double z,double v,double lim,double&lo,double&hi){
 if(fabs(v)<1e-14)return fabs(z)<=lim+1e-12 && lo<=hi;
 double a=(-lim-z)/v,b=(lim-z)/v;
 if(a>b)std::swap(a,b);lo=std::max(lo,a);hi=std::min(hi,b);return lo<=hi+1e-13;
}
extern "C" int exhaustive_phase(double L,double theta,double* best_t,int* probes){
 std::vector<P>A;double c=cos(theta),s=sin(theta),h=.5*(fabs(c)+fabs(s));
 double d=std::fmod(L/2.-.5,1.);if(d<0)d++;
 for(int i=0;L/2.-.5-i>-1e-10;i++)for(int j=0;L/2.-.5-j>-1e-10;j++){
   double x=L/2.-.5-i,y=L/2.-.5-j;if(d<.5-1e-10&&x<.5-1e-10)continue;A.push_back({x,y});}
 std::vector<double> events={0.,1.};auto add=[&](double v){events.push_back(std::max(0.,std::min(1.,v)));};
 for(int i=0;i<int(L);i++)for(int j=0;j<int(L);j++){
   P p={c*i-s*(j+1),s*i+c*(j+1)},v={c+s,s-c};
   double lo=0.,hi=1.;if(!clip(p[0],v[0],L/2-h+slack,lo,hi)||!clip(p[1],v[1],L/2-h+slack,lo,hi))continue; add(lo);add(hi);
   for(int k=0;k<4;k++,p=rot(p),v=rot(v))for(auto a:A){
      double l=lo,r=hi,x=p[0]-a[0],y=p[1]-a[1],lim=.5+h-slack;
      if(clip(x,v[0],lim,l,r)&&clip(y,v[1],lim,l,r)&&clip(c*x+s*y,c*v[0]+s*v[1],lim,l,r)&&clip(-s*x+c*y,-s*v[0]+c*v[1],lim,l,r)){
       add(l);add(r);
      }
   }
 }
 std::sort(events.begin(),events.end());events.erase(std::unique(events.begin(),events.end(),[](double x,double y){return fabs(x-y)<1e-12;}),events.end());
 int mx=0,num=0;for(int e=0;e<int(events.size());e++)for(int half=0;half<1+(e>0);half++){
    double t=half?(events[e]+events[e-1])*.5:events[e];int n=core(L,theta,t,nullptr);num++;
    if(n>mx){mx=n;*best_t=t;}
 }
 *probes=num;return mx;
}
