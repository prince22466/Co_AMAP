#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <vector>
using namespace std;
const double G=3e-7,pi=acos(-1),INF=1e100;
struct Row{int m;double t,x,hx,hy,y0,c,s,l;};
struct Pick{Row a;double y;};
struct Ans{int upper;vector<Pick> shape;};
double h(const Row &p,double nx,double ny){return p.l*abs(nx*p.c+ny*p.s)+.5*abs(-nx*p.s+ny*p.c);}
double dy(const Row &p,const Row &q){
 double best=INF;
 for(auto [nx,ny]:vector<pair<double,double>>{{0.,1.},{-p.s,p.c},{-q.s,q.c}}){
  best=min(best,(h(p,nx,ny)+h(q,nx,ny)+G-nx*(q.x-p.x))/ny);
 }
 // y-sorted center chronology, a defined family assumption.
 return max(best,G);
}
Ans solve(double L,double a,double b,int mode){
 vector<Row> R;
 int bound=int(floor(L*max(0.,a+.5*b*L)+2));
 if(a<0)bound=int(floor(max(0.,a+b*L)*max(0.,L+a/b)/2+2));
 if(bound<=0)return {0,{}};
 for(int m=1;m<=int(L);m++){
  vector<double> A={0.};
  if(mode==1)A={5*pi/180.};if(mode==2)A={-5*pi/180.};
  if(mode==3){
   for(double t:{.8,2.,4.,6.,9.,13.,17.,22.,28.,33.}){A.push_back(t*pi/180);A.push_back(-t*pi/180);}
   double t=2*atan(1./m)+1.e-9;
   if(t<33*pi/180){A.push_back(t);A.push_back(-t);}
  }
  for(double t:A){
   double c=cos(t),s=sin(t),l=(m+(m-1)*G)/2;
   Row p{m,t,0.,0.,0.,0.,c,s,l};
   p.hx=h(p,1,0);p.hy=h(p,0,1);p.x=p.hx+G;
   p.y0=max(p.hy+G,(p.x+h(p,1,-b)+G-a)/b);
   if(p.y0+p.hy<=L-G&&p.x+p.hx<=L-G)R.push_back(p);
  }
 }
 if(R.empty())return {0,{}};
 int M=R.size();
 vector<double> D(M*M);
 for(int j=0;j<M;j++)for(int i=0;i<M;i++)D[j*M+i]=dy(R[i],R[j]);
 vector<double> Y((bound+1)*M,INF);vector<int> Prev((bound+1)*M,-2);
 for(int n=1;n<=bound;n++)for(int j=0;j<M;j++){
  const auto &r=R[j];if(r.m>n)continue;
  double y=INF;int p=-1;
  if(r.m==n)y=r.y0;
  else{
   const double *U=&Y[(n-r.m)*M];
   const double *H=&D[j*M];
   for(int i=0;i<M;i++)if(U[i]+H[i]<y){y=U[i]+H[i];p=i;}
   y=max(r.y0,y);
  }
  if(y+r.hy<=L-G){Y[n*M+j]=y;Prev[n*M+j]=p;}
 }
 int cap=0;
 vector<Pick> ans;
 for(int n=bound;n>0;n--){
  for(int j=0;j<M;j++)if(Y[n*M+j]<INF*.5){
   if(!cap)cap=n;
   vector<Pick> Q;int z=n,u=j;
   while(z){int next=Prev[z*M+u];Q.push_back({R[u],Y[z*M+u]});z-=R[u].m;u=next;}
   reverse(Q.begin(),Q.end());
   bool good=true;
   for(int i=0;i<(int)Q.size();i++)for(int k=0;k<i;k++)
      if(Q[k].y+dy(Q[k].a,Q[i].a)>Q[i].y+1e-9)good=false;
   if(good)return {cap,Q};
  }
 }
 return {cap,ans};
}
int len(const vector<Pick>&q){int s=0;for(auto v:q)s+=v.a.m;return s;}
void put(ostream&o,const vector<Pick>&q){
 o<<"[";bool first=true;
 for(auto r:q){if(!first)o<<",";first=false;o<<"["<<r.a.m<<","<<r.a.t<<","<<r.a.x<<","<<r.y<<"]";}
 o<<"]";
}
int main(int argc,char**argv){
 ofstream J(argv[1]);J<<setprecision(16);
 for(int k:{21,25,29,31})for(double delta:{.60,.28,.005}){
  double L=k-delta,span=k+(k-1)*G;
  double beta=atan2(1.,span)+acos((L-8*G)/hypot(span,1.));
  double b=tan(beta),C=cos(beta),eta=(1+2*G)/C;
  double edge=.5*(span*sin(beta)+C)+4*G;
  int maxQ=(int)floor((L-2*edge)/eta)+1;
  for(int cut:{1,3,5,7,10})for(double f:{.23,.38,.50}){
   int q=maxQ-cut;if(q<3)continue;
   double x0=edge+f*(L-2*edge-(q-1)*eta);
   double a=x0-.5*b*L-(.5+G)/C;
   double d=L-(x0+(q-1)*eta)-.5*b*L-(.5+G)/C;
   vector<Ans> U,V;
   for(int i=0;i<4;i++){U.push_back(solve(L,a,b,i));V.push_back(solve(L,d,b,i));}
   auto val=[](const Ans&A){return len(A.shape);};
   auto best=[&](const vector<Ans>&A){return (int)(max_element(A.begin(),A.begin()+3,[&](auto u,auto v){return val(u)<val(v);})-A.begin());};
   int ia=best(U),ib=best(V);
   int ma=val(U[3])>=val(U[ia])?3:ia,mb=val(V[3])>=val(V[ib])?3:ib;
   int pl=q*k+val(U[ma])+val(V[mb]);
   int cap=q*k+max({U[0].upper,U[1].upper,U[2].upper,U[3].upper})
                      +max({V[0].upper,V[1].upper,V[2].upper,V[3].upper});
   J<<"{\"L\":"<<L<<",\"k\":"<<k<<",\"q\":"<<q<<",\"f\":"<<f
    <<",\"beta\":"<<beta<<",\"x0\":"<<x0<<",\"a\":["<<a<<","<<d<<"],\"physical\":"<<pl
    <<",\"axis\":"<<q*k+val(U[0])+val(V[0])<<",\"common\":"<<q*k+val(U[ia])+val(V[ib])
    <<",\"ceiling\":"<<cap<<",\"left\":";put(J,U[ma].shape);J<<",\"right\":";put(J,V[mb].shape);J<<"}\n";
  }
  J.flush();cout<<L<<" completed"<<endl;
 }
}
