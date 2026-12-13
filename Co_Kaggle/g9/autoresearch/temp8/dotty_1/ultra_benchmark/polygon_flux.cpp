// Exact convex polygon clipping and analytic shape-flux derivatives for rigid unit squares.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
struct XY{double x,y;};
XY operator+(XY a,XY b){return {a.x+b.x,a.y+b.y};}
XY operator-(XY a,XY b){return {a.x-b.x,a.y-b.y};}
XY operator*(double s,XY a){return {s*a.x,s*a.y};}
double dot(XY a,XY b){return a.x*b.x+a.y*b.y;}
double det(XY a,XY b){return a.x*b.y-a.y*b.x;}
XY J(XY a){return {-a.y,a.x};}
struct Tile{
 XY c;
 std::array<XY,2> u;
 std::array<XY,4> v;
};
Tile tile(const double *x){
 Tile q;
 q.c={x[0],x[1]};q.u[0]={cos(x[2]),sin(x[2])};q.u[1]=J(q.u[0]);
 q.v={q.c-.5*q.u[0]-.5*q.u[1],q.c+.5*q.u[0]-.5*q.u[1],
      q.c+.5*q.u[0]+.5*q.u[1],q.c-.5*q.u[0]+.5*q.u[1]};
 return q;
}
int clip(const XY *src,int n,XY *dst,XY origin,XY normal){
 if(n==0)return 0;
 int m=0;
 for(int k=0;k<n;k++){
   XY x=src[k],y=src[(k+1)%n];
   double L=.5-dot(x-origin,normal),R=.5-dot(y-origin,normal);
   if(L>=0.)dst[m++]=x;
   if((L<0.&&R>0.)||(L>0.&&R<0.))dst[m++]=x+(L/(L-R))*(y-x);
 }
 return m;
}
double volume(const Tile&a,const Tile&b){
 XY d=a.c-b.c;
 if(dot(d,d)>2.001)return 0.;
 // convex square clipping adds at most one vertex per halfplane
 XY X[12],Y[12];
 for(int i=0;i<4;i++) X[i]=a.v[i];
 int n=4;
 for(XY u:b.u){
   n=clip(X,n,Y,b.c,u);
   n=clip(Y,n,X,b.c,-1.*u);
   if(n<3)return 0.;
 }
 double A=0.;
 for(int i=1;i+1<n;i++)A+=det(X[i]-X[0],X[i+1]-X[0]);
 return std::max(0.,.5*A);
}
void flux(const Tile&a,const Tile&b,double *g){
 for(int i=0;i<4;i++){
   XY x=a.v[i],step=a.v[(i+1)%4]-x;
   double lo=0.,hi=1.;bool coincident=false;
   for(XY U:b.u){
     double d=dot(x-b.c,U),s=dot(step,U);
     if(std::abs(s)<1e-14){
       if(std::abs(d)>.5+1e-14){lo=2.;break;}
       if(std::abs(std::abs(d)-.5)<2e-13)coincident=true;
     }else{
       double l=(-.5-d)/s,r=(.5-d)/s;
       if(l>r)std::swap(l,r);
       lo=std::max(lo,l);hi=std::min(hi,r);
     }
   }
   if(hi-lo<1e-15)continue;
   XY n=-1.*J(step),center=x+(.5*(lo+hi))*step;
   double l=(hi-lo)*(coincident?.5:1.);
   g[0]+=l*n.x;g[1]+=l*n.y;g[2]+=l*dot(n,J(center-a.c));
 }
}
extern "C" double overlap_sq_flux(const double*x,double *g){
 Tile a=tile(x),b=tile(x+3);
 for(int i=0;i<6;i++)g[i]=0.;
 double A=volume(a,b);
 if(A>1e-14){flux(a,b,g);flux(b,a,g+3);}
 return A;
}
extern "C" double square_total(const double*x,int n,double L,double tau,double *g,double *raw){
 std::vector<Tile> q;q.reserve(n);
 double f=0.;
 *raw=0.;
 for(int i=0;i<n;i++){
   q.push_back(tile(x+3*i));
   auto a=q.back();double c=a.u[0].x,s=a.u[0].y;
   double h=.5*(std::abs(c)+std::abs(s))+2e-8;
   double dh=.5*(-s*((0<c)-(c<0))+c*((0<s)-(s<0)));
   double lowX=std::max(0.,h-a.c.x),highX=std::max(0.,h+a.c.x-L);
   double lowY=std::max(0.,h-a.c.y),highY=std::max(0.,h+a.c.y-L);
   f+=lowX*lowX+lowY*lowY+highX*highX+highY*highY;
   g[3*i]=2.*(highX-lowX);g[3*i+1]=2.*(highY-lowY);
   g[3*i+2]=2.*dh*(highX+lowX+highY+lowY);
 }
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
   double O=volume(q[i],q[j]);
   if(O<1e-14)continue;
   *raw+=O;
   // Same monotone transition for all trials: linear in area far from zero,
   // quadratic close to zero to limit edge-on-edge derivative jumps.
   double z=O/(O+tau);
   f+=O*z;
   double beta=z*(2.-z);
   double da[3]={},db[3]={};
   flux(q[i],q[j],da);flux(q[j],q[i],db);
   for(int k=0;k<3;k++){
     g[3*i+k]+=beta*da[k];g[3*j+k]+=beta*db[k];
   }
 }
 return f;
}
