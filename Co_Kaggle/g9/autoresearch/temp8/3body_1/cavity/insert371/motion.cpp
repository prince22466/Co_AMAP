#include "../exchange29/edges.cpp"
// A continuous interpolation of orientation-independent disk repulsion
// and actual signed SAT separation; intermediate model is a proxy only.
extern "C" double motion(int n,const double*p,const int*ij,int K,double L,double frac,double*g,double*stats){
 memset(g,0,3*n*sizeof(double));double f=0;stats[0]=stats[1]=0;
 for(int k=0;k<K;k++){
 int i=ij[k*2],j=ij[k*2+1];double a[3]={},b[3]={},de;
 if(j<n){
  double dx=p[3*i]-p[3*j],dy=p[3*i+1]-p[3*j+1],r2=dx*dx+dy*dy;if(r2>2.00001)continue;double r=std::sqrt(std::max(1e-14,r2));
  if(frac>0){de=edge(p,n,i,j,L,a,b);for(int h=0;h<3;h++){a[h]*=frac;b[h]*=frac;}}else de=0;
  de=frac*de+(1-frac)*(r-1);a[0]+=(1-frac)*dx/r;a[1]+=(1-frac)*dy/r;b[0]-=(1-frac)*dx/r;b[1]-=(1-frac)*dy/r;
 }else{
  int z=j-n,k=z%2;double sg=z<2?1:-1;de=edge(p,n,i,j,L,a,b);de=frac*de+(1-frac)*(.5*L+sg*p[3*i+k]-.5);a[2]*=frac;
 }
 if(de>=0)continue;double weight=j<n?1.:2.;stats[j>=n]=std::max(stats[j>=n],-de);f+=weight*de*de;
 for(int h=0;h<3;h++){g[3*i+h]+=2*weight*de*a[h];if(j<n)g[3*j+h]+=2*weight*de*b[h];}
 }return f;
}
