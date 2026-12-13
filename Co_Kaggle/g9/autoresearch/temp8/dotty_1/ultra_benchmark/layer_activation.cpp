// Piecewise pair stiffness by immutable tile labels; all moving tiles stay full unit size.
#include "polygon_flux.cpp"
extern "C" double labelled_total(const double*x, const int*label,int n,double L,double tau,
                                  double within,double cross_weight,double *g,double *raw){
 std::vector<Tile> q;q.reserve(n);
 double f=0.;
 raw[0]=raw[1]=0.;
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
   bool cross=label[i]!=label[j];
   raw[cross]+=O;
   double W=cross?cross_weight:within;
   if(W==0.)continue;
   double z=O/(O+tau);
   f+=W*O*z;
   double beta=W*z*(2.-z);
   double da[3]={},db[3]={};
   flux(q[i],q[j],da);flux(q[j],q[i],db);
   for(int a=0;a<3;a++){
      g[3*i+a]+=beta*da[a];g[3*j+a]+=beta*db[a];
   }
 }
 return f;
}
