#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
// x=(cx,cy,angle)_i, final container side; box center and orientation fixed.
extern "C" double loss(const double*x,int n,double*g){
 const double s=.028,B=32.,K=45.,p=.018,C=sqrt(1+s*s)+s-1;double L=x[3*n],E=L*p;std::memset(g,0,(3*n+1)*sizeof(double));g[3*n]=p;
 auto pos=[&](double z,double &grad){double a=K*z,sp=std::max(0.,z)+std::log1p(std::exp(-std::abs(a)))/K;double sig=a>=0?1/(1+exp(-a)):exp(a)/(1+exp(a));grad=sp*sig;return .5*sp*sp;};
 std::vector<double>co(n),si(n);for(int i=0;i<n;i++){double a=x[3*i+2],c=cos(a),d=sin(a);co[i]=c;si[i]=d;double r=sqrt(c*c+s*s),t=sqrt(d*d+s*s),h=.5*(r+t-C),dh=.5*c*d*(1/t-1/r);for(int k=0;k<2;k++)for(int sg:{-1,1}){double v;E+=pos(sg*x[3*i+k]+h-L/2,v);g[3*i+k]+=v*sg;g[3*i+2]+=v*dh;g[3*n]-=v*.5;}}
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){double c=co[i]*co[j]+si[i]*si[j],d=si[i]*co[j]-co[i]*si[j],cc=sqrt(c*c+s*s),dd=sqrt(d*d+s*s);double H=.5*(1+cc+dd-C),dh=.5*c*d*(1/dd-1/cc);
 double dx=x[3*i]-x[3*j],dy=x[3*i+1]-x[3*j+1],u[]={co[i],-si[i],co[j],-si[j]},v[]={si[i],co[i],si[j],co[j]},Z[4],G[4],W[4],mx=-1e30;
 for(int k=0;k<4;k++){double t=dx*u[k]+dy*v[k];Z[k]=sqrt(t*t+s*s);G[k]=t/Z[k];mx=std::max(mx,Z[k]);}
 double sw=0;for(int k=0;k<4;k++){W[k]=exp(B*(Z[k]-mx));sw+=W[k];}double z=H-mx-std::log(sw/4)/B,der;E+=pos(z,der);double gx=0,gy=0,ai=dh,aj=-dh;
 for(int k=0;k<4;k++){double t=W[k]/sw*G[k];gx-=t*u[k];gy-=t*v[k];double da=t*(-dx*v[k]+dy*u[k]);if(k<2)ai-=da;else aj-=da;}
 g[3*i]+=der*gx;g[3*j]-=der*gx;g[3*i+1]+=der*gy;g[3*j+1]-=der*gy;g[3*i+2]+=der*ai;g[3*j+2]+=der*aj;
 }
 return E;
}
