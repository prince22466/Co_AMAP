#include "../recover29/overlap.cpp"
// signed separation of two tiles, and its derivative for a winning SAT axis.
double edge(const double *p,int n,int i,int j,double L,double *ga,double *gb){
 auto a=sq(p[3*i],p[3*i+1],p[3*i+2]);if(j>=n){int z=j-n,k=z%2;double s=z<2?1:-1;ga[k]=s; double c=a.u.x,t=a.u.y;ga[2]=-.5*((c>0?-t:t)+(t>0?c:-c));if(fabs(c*t)<1e-12)ga[2]=0;return L*.5+s*p[3*i+k]-.5*(fabs(c)+fabs(t));}
 auto b=sq(p[3*j],p[3*j+1],p[3*j+2]);P U[4]={a.u,a.v,b.u,b.v},d=sub(a.c,b.c);double best=-1e20;int k=0;
 for(int h=0;h<4;h++){double z=fabs(dot(d,U[h]))-rad(a,U[h])-rad(b,U[h]);if(z>best){best=z;k=h;}}
 P u=U[k];double s=dot(d,u)>=0?1:-1;ga[0]=s*u.x;ga[1]=s*u.y;gb[0]=-ga[0];gb[1]=-ga[1];double da=a.a-b.a;
 double h=.5*((cos(da)>=0?-sin(da):sin(da))+(sin(da)>=0?cos(da):-cos(da)));
 if(fabs(cos(da)*sin(da))<1e-12)h=0;
 ga[2]=-h;gb[2]=h;(k<2?ga:gb)[2]+=s*dot(d,perp(u));return best;
}
extern "C" double springs(int n,const double*p,double L,int k,const int*ij,const double*y,const double*w,double*g){
 double f=0;for(int e=0;e<k;e++){int i=ij[2*e],j=ij[2*e+1];double a[3]={},b[3]={},v=edge(p,n,i,j,L,a,b)-y[e];if(y[e]>0&&v>=0)continue;f+=w[e]*v*v;for(int h=0;h<3;h++){g[3*i+h]+=2*w[e]*v*a[h];if(j<n)g[3*j+h]+=2*w[e]*v*b[h];}}return f;
}
extern "C" void ineq(int n,const double*p,double L,int k,const int*ij,double*out,double*d){
 memset(d,0,sizeof(double)*k*(3*n+1));for(int e=0;e<k;e++){int i=ij[2*e],j=ij[2*e+1];double a[3]={},b[3]={};out[e]=edge(p,n,i,j,L,a,b);double*z=d+e*(3*n+1);for(int h=0;h<3;h++){z[3*i+h]=a[h];if(j<n)z[3*j+h]=b[h];}if(j>=n)z[3*n]=.5;}
}
