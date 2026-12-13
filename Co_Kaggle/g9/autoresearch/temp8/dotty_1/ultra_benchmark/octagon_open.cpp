// Matched-area D4 octagonal support constraints, same exact tile pair area.
#include "polygon_flux.cpp"
extern "C" double oct_total(const double*x,int n,double L,double cut,double tau,double *g,double *raw){
 const double D=std::sqrt(.5);
 const double half=L/std::sqrt(4.-2.*cut*cut);
 const double diag=(2.-cut)*half*D;
 const std::array<XY,8> normals={XY{1,0},XY{-1,0},XY{0,1},XY{0,-1},
                                   XY{D,D},XY{D,-D},XY{-D,D},XY{-D,-D}};
 double f=0.;
 raw[0]=raw[1]=raw[2]=0.;
 std::vector<Tile> q;q.reserve(n);
 for(int i=0;i<n;i++){
   q.push_back(tile(x+3*i));auto a=q.back();
   XY c=a.c-XY{L*.5,L*.5};
   g[3*i]=g[3*i+1]=g[3*i+2]=0.;
   for(int j=0;j<8;j++){
     XY u=normals[j];
     double p=dot(u,a.u[0]),s=dot(u,a.u[1]);
     double h=.5*(std::abs(p)+std::abs(s))+2e-8;
     double F=std::max(0.,dot(u,c)+h-(j<4?half:diag));
     if(F==0.)continue;
     double dh=.5*(((0<p)-(p<0))*s-((0<s)-(s<0))*p);
     f+=F*F;raw[j<4?1:2]+=F*F;
     g[3*i]+=2.*F*u.x;g[3*i+1]+=2.*F*u.y;g[3*i+2]+=2.*F*dh;
   }
 }
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
   double O=volume(q[i],q[j]);
   if(O<1e-14)continue;
   raw[0]+=O;
   double z=O/(O+tau);f+=O*z;
   double beta=z*(2.-z);
   double da[3]={},db[3]={};
   flux(q[i],q[j],da);flux(q[j],q[i],db);
   for(int k=0;k<3;k++){
     g[3*i+k]+=beta*da[k];g[3*j+k]+=beta*db[k];
   }
 }
 return f;
}
