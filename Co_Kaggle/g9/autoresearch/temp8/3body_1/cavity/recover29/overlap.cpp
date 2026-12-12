#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
// Tiny convex polygon kernels. Derivatives of area are boundary integrals.
struct P {double x,y;};
inline P add(P a,P b){return {a.x+b.x,a.y+b.y};}
inline P sub(P a,P b){return {a.x-b.x,a.y-b.y};}
inline P mul(P a,double k){return {k*a.x,k*a.y};}
inline double dot(P a,P b){return a.x*b.x+a.y*b.y;}
inline P perp(P p){return {-p.y,p.x};}
struct Q{P c,u,v;double a;};
Q sq(double x,double y,double a){P u={cos(a),sin(a)};return {{x,y},u,perp(u),a};}
double rad(const Q& q,P u){return .5*(fabs(dot(q.u,u))+fabs(dot(q.v,u)));}
double depth(const Q& a,const Q& b,P& wr){
 P d=sub(a.c,b.c),U[4]={a.u,a.v,b.u,b.v};double best=1e10;
 for(P u:U){double t=dot(d,u),z=rad(a,u)+rad(b,u)-fabs(t);if(z<best){best=z;wr=mul(u,t>=0?1:-1);}}
 return best;
}
// Portions of the four face segments of A inside B. Their oriented
// boundary integrals give translational/angular derivative and signed area.
double boundary(const Q& a,const Q& b,double*g){
 P normals[4]={a.u,a.v,mul(a.u,-1),mul(a.v,-1)};double area=0;
 P center=mul(add(a.c,b.c),.5);
 for(P normal:normals){P t=perp(normal);P mid=add(a.c,mul(normal,.5));P d=sub(mid,b.c);double lo=-.5,hi=.5;
  for(P n:{b.u,b.v}){double e=dot(d,n),f=dot(t,n);if(fabs(f)<1e-12){if(fabs(e)>.50000000000001){hi=-1;break;}}else{double s=(-.5-e)/f,r=(.5-e)/f;lo=std::max(lo,std::min(s,r));hi=std::min(hi,std::max(s,r));}}
  if(hi<=lo)continue;
  double len=hi-lo,v=.5*(lo+hi);P m=add(mid,mul(t,v));
  g[0]+=len*normal.x;g[1]+=len*normal.y;g[2]+=len*dot(normal,perp(sub(m,a.c)));
  area+=.5*len*dot(normal,sub(m,center));
 }
 return area;
}
extern "C" double loss(int n,const double*p,double L,int mode,double*g,double*stats){
 std::vector<Q> q;memset(g,0,sizeof(double)*3*n);double f=0;stats[0]=stats[1]=0;
 for(int i=0;i<n;++i){q.push_back(sq(p[3*i],p[3*i+1],p[3*i+2]));auto z=q.back();double c=z.u.x,s=z.u.y;
  double h=.5*(fabs(c)+fabs(s));double dh=.5*((c>0?-s:s)+(s>0?c:-c));if(fabs(c*s)<1e-12)dh=0;
  for(int j=0;j<2;++j){double pos=p[3*i+j];double wall=fabs(pos)+h-L/2;if(wall>0){stats[1]=std::max(stats[1],wall);f+=2*wall*wall;g[3*i+j]+=4*wall*(pos>0?1:-1);g[3*i+2]+=4*wall*dh;}}
 }
 for(int i=0;i<n;++i)for(int j=0;j<i;++j){
  P d=sub(q[i].c,q[j].c);if(dot(d,d)>2.0000001)continue;
  P w;double dep=depth(q[i],q[j],w);if(dep<=1e-13)continue;stats[0]=std::max(stats[0],dep);
  if(mode==0){f+=dep*dep;double t=2*dep;
   g[3*i]-=t*w.x;g[3*i+1]-=t*w.y;g[3*j]+=t*w.x;g[3*j+1]+=t*w.y;
   for(int h:{i,j}){auto old=q[h];double eps=2e-6; q[h]=sq(old.c.x,old.c.y,old.a+eps);double plus=depth(q[i],q[j],w);q[h]=sq(old.c.x,old.c.y,old.a-eps);double minus=depth(q[i],q[j],w);q[h]=old;g[3*h+2]+=t*(plus-minus)/(2*eps);}
  }else{
   // Exact shared parallel boundaries lead to double counting in boundary-area
   // sums. Compute the value by clipping the actual four vertices instead.
   P S[12],T[12];int m=0;
   for(auto uv: {P{-1,-1},P{1,-1},P{1,1},P{-1,1}})S[m++]=add(q[i].c,mul(add(mul(q[i].u,uv.x),mul(q[i].v,uv.y)),.5));
   for(P norm:{q[j].u,q[j].v,mul(q[j].u,-1),mul(q[j].v,-1)}){int k=0;
    for(int e=0;e<m;++e){P a=S[e],b=S[(e+1)%m];double A=dot(sub(a,q[j].c),norm)-.5,B=dot(sub(b,q[j].c),norm)-.5;
     if(A<=0)T[k++]=a;if((A<0&&B>0)||(A>0&&B<0))T[k++]=add(a,mul(sub(b,a),A/(A-B)));}
    m=k;for(int e=0;e<m;++e)S[e]=T[e];}
   double ar=0;for(int e=1;e+1<m;++e){P x=sub(S[e],S[0]),y=sub(S[e+1],S[0]);ar+=.5*(x.x*y.y-x.y*y.x);}if(ar<=0)continue;
   // Area^(3/2) is C1 at zero and attenuates tiny slivers less than area^2.
   double scale=1.5*sqrt(ar);f+=ar*sqrt(ar);double a[3]={},b[3]={};boundary(q[i],q[j],a);boundary(q[j],q[i],b);
   for(int h=0;h<3;++h){g[3*i+h]+=scale*a[h];g[3*j+h]+=scale*b[h];}
  }
 }
 return f;
}
