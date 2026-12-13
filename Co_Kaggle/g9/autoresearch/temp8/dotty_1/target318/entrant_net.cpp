// Grid-net upper screen for a single entrant around fixed owned donor poses.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>
struct XY{double x,y;};
XY operator-(XY a,XY b){return {a.x-b.x,a.y-b.y};}
double dot(XY a,XY b){return a.x*b.x+a.y*b.y;}
XY J(XY a){return {-a.y,a.x};}
using namespace std;
struct Tile{XY c,u,v;};
int main(int argc,char**argv){
 if(argc!=7)return 2;
 double L=stod(argv[1]);int M=stoi(argv[2]),K=stoi(argv[3]);double inset=stod(argv[4]);
 ifstream p(argv[5]);ifstream se(argv[6]);double x,y,a;
 vector<Tile> q;vector<XY> seam;
 while(p>>x>>y>>a){XY u{cos(a),sin(a)};q.push_back({{x,y},u,J(u)});}
 while(se>>x>>y)seam.push_back({x,y});
 const double pi=3.1415926535897932384626433832795;
 const double scale=1.-inset;
 double best=-1.,bx=0,by=0,ba=0,seambest=-1.;long long nc=0,half=0,quarter=0;
 vector<int> v;
 for(int ix=0;ix<=M;ix++)for(int iy=0;iy<=M;iy++){
   XY x{L*ix/M,L*iy/M};
   v.clear();
   for(int j=0;j<int(q.size());j++){
     XY d=x-q[j].c;
     if(dot(d,d)<=2.004)v.push_back(j); // any overlap with entrants at most unit requires < sqrt(2)
   }
   bool close=false;for(auto u:seam){XY z=x-u;if(dot(z,z)<.64){close=true;break;}}
   double cell=-1.;
   for(int k=0;k<K;k++){
     double a=pi*.5*k/K;
     XY u{cos(a),sin(a)},w=J(u);
     double r=min(min(x.x,L-x.x),min(x.y,L-x.y))*2./(fabs(u.x)+fabs(u.y));
     r=min(r,1.);
     for(int j:v){
       const Tile t=q[j];XY d=t.c-x;
       double sup=fabs(dot(u,t.u))+fabs(dot(u,t.v));
       double r0=2.*max(fabs(dot(u,d)),fabs(dot(w,d)))-scale*sup;
       double r1=(2.*max(fabs(dot(t.u,d)),fabs(dot(t.v,d)))-scale)/sup;
       r=min(r,max(r0,r1));
       if(r<0.)break;
     }
     if(r>best){best=r;bx=x.x;by=x.y;ba=a;}
     if(close)seambest=max(seambest,r);
     cell=max(cell,r);
   }
   if(cell>.5)half++;if(cell>.25)quarter++;nc++;
 }
 const double rho=L*sqrt(2.)/(2.*M), th=pi/(4.*K);
 double ub=best*(1.+th)+2.*rho+1e-8;
 cout<<setprecision(17)<<best<<" "<<bx<<" "<<by<<" "<<ba<<" "<<seambest<<" "<<ub<<" "<<half<<" "<<quarter<<" "<<nc<<"\n";
}
