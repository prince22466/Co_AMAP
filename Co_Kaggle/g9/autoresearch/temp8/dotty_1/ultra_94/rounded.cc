// Exact separating-support maximization for equal rounded squares (square + disk).
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
struct V{double x,y;V operator+(V b)const{return {x+b.x,y+b.y};}V operator-(V b)const{return {x-b.x,y-b.y};}V operator*(double s)const{return{x*s,y*s};}};
static double dot(V a,V b){return a.x*b.x+a.y*b.y;}
static V perp(V a){return{-a.y,a.x};}
static double sgn(double a){return (a>0)-(a<0);}
static V axis(double theta){return{cos(theta),sin(theta)};}
static double maxgap(V d,V ei,V ej,double b,double r,V& best,int& who){
 V axs[]={ei,perp(ei),ej,perp(ej)};
 who=-1;
 if(b<1e-14){
   double L=sqrt(dot(d,d));best=(L>1e-14)?d*(1/L):V{1,0};return L-2*r;
 }
 double g=-1e30;
 for(int a=0;a<4;a++){V n=axs[a];
   double g0=fabs(dot(n,d));
   double other=0;for(auto u:axs)other+=fabs(dot(n,u));
   double p=g0-b*other-2*r;
   if(p>g){g=p;best=n*(dot(n,d)>=0?1:-1);who=a/2;}
 }
 // In each possible Minkowski vertex normal cone the support is linear.
 // An interior optimum, if any, points from that vertex to d.
 if(r>0.){
   for(int m=0;m<16;m++){
     V vert{0,0};for(int k=0;k<4;k++)vert=vert+axs[k]*((m>>k&1)?b:-b);
     V w=d-vert;
     bool inside=true;
     for(int k=0;k<4&&inside;k++)if(((m>>k&1)?1:-1)*dot(w,axs[k])<-1e-13)inside=false;
     if(!inside)continue;
     double L=sqrt(dot(w,w));
     if(L<=1e-14)continue;
     if(L-2*r>g){g=L-2*r;best=w*(1/L);who=-1;}
   }
 }
 return g;
}
extern "C" double gap(double x,double y,double a,double c,double b,double r){
  V n;int k;return maxgap({x,y},axis(a),axis(c),b,r,n,k);
}
extern "C" double ev2(int n,const double* z,double L,double b,double r,double* grad){
 double E=0;
 std::vector<V> e(n);
 std::fill(grad,grad+3*n,0.0);
 for(int i=0;i<n;++i){
   double x=z[3*i],y=z[3*i+1],a=z[3*i+2];V u=e[i]=axis(a);
   double h=b*(fabs(u.x)+fabs(u.y))+r;
   double dh=b*(-u.y*sgn(u.x)+u.x*sgn(u.y));
   for(int t=0;t<2;++t){
     double v=t?y:x,p=fabs(v)+h-.5*L+1.e-8;
     if(p>0){E+=p*p;grad[3*i+t]+=2*p*sgn(v);grad[3*i+2]+=2*p*dh;}
   }
 }
 double cut=2*(sqrt(2.)*b+r)+2.e-8;
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
   V d{z[3*j]-z[3*i],z[3*j+1]-z[3*i+1]};
   if(dot(d,d)>cut*cut)continue;
   V k;int face;
   double p=1e-8-maxgap(d,e[i],e[j],b,r,k,face);
   if(p<=0)continue;
   E+=p*p;
   double w=2*p;
   grad[3*i]+=w*k.x;grad[3*j]-=w*k.x;grad[3*i+1]+=w*k.y;grad[3*j+1]-=w*k.y;
   for(int m:{i,j}){
     V u=e[m],v=perp(u);
     // At a face normal, the selected normal can rotate with one tile. For
     // a projection kink use the explicit branch derivative where possible.
     double grad2=b*(sgn(dot(k,u))*dot(k,v)-sgn(dot(k,v))*dot(k,u));
     if((m==i&&face==0)||(m==j&&face==1)){
        V dk=perp(k);
        double inner=0.;
        for(V uu:{e[i],perp(e[i]),e[j],perp(e[j])})inner+=sgn(dot(k,uu))*dot(dk,uu);
        grad2+=b*inner-dot(d,dk);
     }
     grad[3*m+2]+=w*grad2;
   }
 }
 return E;
}
