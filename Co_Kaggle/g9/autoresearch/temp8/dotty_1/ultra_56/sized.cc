// Piecewise differentiable exact SAT loss for independently sized squares.
#include <cmath>
#include <vector>
#include <algorithm>
extern "C" double contact(int n,const double* z,const double* s,double L,double* grad,double* peak){
 double E=0;
 *peak=0.;
 std::vector<double> cs(n),sn(n);
 std::fill(grad,grad+3*n,0.0);
 auto sg=[](double x){return (x>0)-(x<0);};
 for(int i=0;i<n;++i){double x=z[3*i],y=z[3*i+1],a=z[3*i+2];double c=cs[i]=cos(a),t=sn[i]=sin(a);double h=(fabs(c)+fabs(t))*.5*s[i],dh=(-t*sg(c)+c*sg(t))*.5*s[i];
  for(int d=0;d<2;++d){double v=d?y:x, p=fabs(v)+h-.5*L+1.e-8;if(p>0){E+=p*p;*peak=std::max(*peak,p);grad[3*i+d]+=2*p*sg(v);grad[3*i+2]+=2*p*dh;}}
 }
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
   double x=z[3*j]-z[3*i],y=z[3*j+1]-z[3*i+1];double rad=(s[i]+s[j])*.707106781187+2e-8;
   if(x*x+y*y>rad*rad)continue;
   double c=cs[i]*cs[j]+sn[i]*sn[j],t=cs[i]*sn[j]-sn[i]*cs[j];
   double u[]={cs[i],-sn[i],cs[j],-sn[j]},v[]={sn[i],cs[i],sn[j],cs[j]};
   double sep=-1e30,h=0;int k=0;
   for(int a=0;a<4;a++){
      double proj=x*u[a]+y*v[a];double d=fabs(proj)-.5*((a<2?s[i]:s[j])+(a<2?s[j]:s[i])*(fabs(c)+fabs(t)));
      if(d>sep){h=proj;sep=d;k=a;}
   }
   double p=1e-8-sep;
   if(p<=0)continue;
   E+=p*p;*peak=std::max(*peak,p);double w=2*p,W=w*sg(h), da=.5*(k<2?s[j]:s[i])*(-t*sg(c)+c*sg(t));
   grad[3*i]+=W*u[k];grad[3*j]-=W*u[k];grad[3*i+1]+=W*v[k];grad[3*j+1]-=W*v[k];
   grad[3*i+2]-=w*da;grad[3*j+2]+=w*da;grad[3*(k<2?i:j)+2]-=W*(-x*v[k]+y*u[k]);
 }
 return E;
}
