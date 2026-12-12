// Periodic extension of the exact calibrated polygon-flux loss.
#include "polygon_flux.cpp"
extern "C" double torus_total(const double*x,int n,double w,double h,double per_shear,
                             double tau,double *g,double *raw){
 std::vector<Tile> q;q.reserve(n);
 for(int i=0;i<n;i++){
   double a[3]={0.,0.,x[3*i+2]};q.push_back(tile(a));
   g[3*i]=g[3*i+1]=g[3*i+2]=0.;
 }
 *raw=0.;
 double f=0.;
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
   double du=x[3*j]-x[3*i],dv=x[3*j+1]-x[3*i+1];
   du-=std::nearbyint(du);dv-=std::nearbyint(dv);
   for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++){
     double y=h*(dv+b),xx=w*(du+a)+per_shear*(dv+b);
     if(xx*xx+y*y>2.001)continue;
     auto Q=q[j];XY d{xx,y};Q.c=d;
     for(auto &v:Q.v)v=v+d;
     double O=volume(q[i],Q);
     if(O<1e-14)continue;
     *raw+=O;
     double z=O/(O+tau);f+=O*z;
     double beta=z*(2.-z);
     double da[3]={},db[3]={};
     flux(q[i],Q,da);flux(Q,q[i],db);
     g[3*i]+=beta*w*da[0];g[3*j]+=beta*w*db[0];
     g[3*i+1]+=beta*(h*da[1]+per_shear*da[0]);g[3*j+1]+=beta*(h*db[1]+per_shear*db[0]);
     g[3*i+2]+=beta*da[2];g[3*j+2]+=beta*db[2];
   }
 }
 return f;
}
