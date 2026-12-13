#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
// Output one record per first cut event: x; yL,nL; yR,nR; commonY,commonN.
// Membership can increase only at a retained upper edge or decrease after
// (lower edge - removed width). Closed-event evaluation dominates open intervals.
extern "C" int cuts(int n,const double* b,double W,double H,double T,double eps,double *out) {
 double dx=std::max(0.,W-T),dy=std::max(0.,H-T),xmax=std::min(T,W),ymax=std::min(T,H);
 std::vector<double>X{0.,xmax},Y{0.,ymax};
 auto add=[](std::vector<double>&v,double s,double l){if(s>=0&&s<=l)v.push_back(s);};
 for(int i=0;i<n;i++){add(X,b[4*i+1]-eps,xmax);add(X,b[4*i]-dx+eps,xmax);add(Y,b[4*i+3]-eps,ymax);add(Y,b[4*i+2]-dy+eps,ymax);}
 auto uniq=[](std::vector<double>&v){std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());};uniq(X);uniq(Y);
 int nw=(n+63)/64;std::vector<uint64_t> ys(Y.size()*nw,0);
 for(int j=0;j<(int)Y.size();j++)for(int i=0;i<n;i++){
   // dy==0 is an identity map; a continuous tile crossing the notional
   // row may still be retained. No positive-width cut is required.
   if(dy==0 || b[4*i+3]-eps<=Y[j]||b[4*i+2]-dy+eps>=Y[j])ys[j*nw+i/64]|=(uint64_t(1)<<(i%64));
 }
 std::vector<uint64_t>A(nw),B(nw);
 for(int xi=0;xi<(int)X.size();xi++){
   double x=X[xi];std::fill(A.begin(),A.end(),0);std::fill(B.begin(),B.end(),0);
   for(int i=0;i<n;i++){if(b[4*i+1]-eps<=x)A[i/64]|=uint64_t(1)<<(i%64);else if(b[4*i]-dx+eps>=x)B[i/64]|=uint64_t(1)<<(i%64);}
   int a=-1,g=-1,c=-1,ia=0,ig=0,ic=0;
   for(int j=0;j<(int)Y.size();j++){
     int l=0,r=0;auto yy=ys.data()+nw*j;for(int k=0;k<nw;k++){l+=__builtin_popcountll(A[k]&yy[k]);r+=__builtin_popcountll(B[k]&yy[k]);}
     if(l>a){a=l;ia=j;}if(r>g){g=r;ig=j;}if(l+r>c){c=l+r;ic=j;}
   }
   double*z=out+7*xi;z[0]=x;z[1]=Y[ia];z[2]=a;z[3]=Y[ig];z[4]=g;z[5]=Y[ic];z[6]=c;
 }
 return X.size();
}
