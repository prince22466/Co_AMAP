#include <cmath>
#include <vector>
#include <algorithm>
struct V {double x,y;};
V add(V a,V b){return {a.x+b.x,a.y+b.y};}
V sub(V a,V b){return {a.x-b.x,a.y-b.y};}
V mul(double t,V a){return {t*a.x,t*a.y};}
V rot(V a){return {-a.y,a.x};}
double dot(V a,V b){return a.x*b.x+a.y*b.y;}
double sign(double a){return (a>0)-(a<0);}
struct Tile{V xy,u,v,b,n;double r,scale;};
Tile put(const double *x,double s,double k){
 double c=cos(x[2]),d=sin(x[2]);V u{c,d},v{-d,c},b=add(v,mul(k,u));
 return {{x[0],x[1]},u,v,b,mul(1./sqrt(1.+k*k),sub(u,mul(k,v))),.5*s,s};
}
double sup(const Tile&q,V n){return q.r*(std::abs(dot(q.u,n))+std::abs(dot(q.b,n)));}
double d_support(const Tile&q,V n){
 double a=dot(q.u,n),b=dot(q.b,n);
 return q.r*(sign(a)*dot(q.v,n)+sign(b)*dot(rot(q.b),n));
}
// Minimal positive penetration over every face normal of the two parallelograms.
extern "C" double pack(int n,const double*x,const double*s,const double*k,double L,double*g,double*peak){
 constexpr double gap=2e-8;
 std::vector<Tile> A;A.reserve(n);double f=0,pk=0;
 for(int i=0;i<n;i++){
   A.push_back(put(x+3*i,s[i],k[i]));
   auto q=A.back();g[3*i]=g[3*i+1]=g[3*i+2]=0.;
   V N[2]={{1,0},{0,1}}; double z[2]={q.xy.x,q.xy.y};
   for(int a=0;a<2;a++){
     double r=sup(q,N[a])+gap, d=d_support(q,N[a]);
     double l=std::max(0.,r-z[a]-.5*L);
     double h=std::max(0.,r+z[a]-.5*L);
     f+=l*l+h*h;pk=std::max(pk,std::max(l,h));
     g[3*i+a]+=2.*(h-l);g[3*i+2]+=2.*(h+l)*d;
   }
 }
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
   const auto &a=A[i],&b=A[j];
   auto d=sub(a.xy,b.xy);
   if(dot(d,d)>4.)continue; // square-side <=1, |shear|<=.28 -> sum radii <1.65.
   V ns[4]={a.v,a.n,b.v,b.n};
   int choice=-1;double p=1e10;
   for(int k0=0;k0<4;k0++){
     auto m=ns[k0];
     double r=sup(a,m)+sup(b,m)+gap-std::abs(dot(d,m));
     if(r<p){p=r;choice=k0;}
   }
   if(p<=0.)continue;
   f+=p*p;pk=std::max(pk,p);
   auto m=ns[choice];
   double v=dot(d,m),w=2.*p,z=sign(v);
   double ta,tb;
   if(choice<2){
     // An axis tied to a: its own support is invariant under a's turn.
     ta=-d_support(b,m)-z*dot(d,rot(m));
     tb=d_support(b,m);
   }else{
     ta=d_support(a,m);
     tb=-d_support(a,m)-z*dot(d,rot(m));
   }
   g[3*i]-=w*z*m.x;g[3*i+1]-=w*z*m.y;g[3*i+2]+=w*ta;
   g[3*j]+=w*z*m.x;g[3*j+1]+=w*z*m.y;g[3*j+2]+=w*tb;
 }
 *peak=pk;return f;
}
