#include <cmath>
#include <vector>
#include <algorithm>
extern "C" double ev(int n,const double* z,double L,double* grad){
 double E=0;
 std::vector<double> cs(n),sn(n);
 std::fill(grad,grad+3*n,0.0);
 auto sg=[](double x){return (x>0)-(x<0);};
 for(int i=0;i<n;++i){double x=z[3*i],y=z[3*i+1],a=z[3*i+2];double c=cs[i]=cos(a),s=sn[i]=sin(a);double h=(fabs(c)+fabs(s))*.5,dh=(-s*sg(c)+c*sg(s))*.5;
  for(int t=0;t<2;++t){double v=t?y:x, p=fabs(v)+h-.5*L+1.e-8;if(p>0){E+=p*p;grad[3*i+t]+=2*p*sg(v);grad[3*i+2]+=2*p*dh;}}
 }
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
   double x=z[3*j]-z[3*i],y=z[3*j+1]-z[3*i+1];if(x*x+y*y>2.00001)continue;
   double c=cs[i]*cs[j]+sn[i]*sn[j],s=cs[i]*sn[j]-sn[i]*cs[j];
   double u[]={cs[i],-sn[i],cs[j],-sn[j]},v[]={sn[i],cs[i],sn[j],cs[j]};
   double sep=-1,h=0;int k=0;
   for(int a=0;a<4;a++){double t=x*u[a]+y*v[a];if(fabs(t)>sep){h=t;sep=fabs(t);k=a;}}
   double p=.5*(1+fabs(c)+fabs(s))+1e-8-sep;
   if(p<=0)continue;
   E+=p*p;double w=2*p, W=w*sg(h), da=.5*(-s*sg(c)+c*sg(s));
   grad[3*i]+=W*u[k];grad[3*j]-=W*u[k];grad[3*i+1]+=W*v[k];grad[3*j+1]-=W*v[k];
   grad[3*i+2]-=w*da;grad[3*j+2]+=w*da;grad[3*(k<2?i:j)+2]-=W*(-x*v[k]+y*u[k]);
 }
 return E;
}
