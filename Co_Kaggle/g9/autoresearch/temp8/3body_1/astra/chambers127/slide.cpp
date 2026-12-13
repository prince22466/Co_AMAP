#include "fast.cpp"
extern "C" int slide(const P*p,int n,const P*q,int m,double L,double dlo,double dhi,double*out){
 vector<pair<double,double>>g;g.reserve(n+m);for(int i=0;i<n;++i){for(int j=0;j<m;++j){double dx=L-p[i].x-q[j].x;if(dx>1.415)break;if(dx<-1.415)continue;
 const P&a=p[i],&b=q[j];double dy=b.y-a.y,r=.5*(1+abs(a.c*b.c+a.s*b.s)+abs(a.c*b.s-a.s*b.c))+2e-8,lo=dlo-10,hi=dhi+10;
 double u[]={a.c,-a.s,b.c,-b.s},v[]={a.s,a.c,b.s,b.c};
 for(int k=0;k<4;k++){double x=u[k]*dx+v[k]*dy;if(abs(v[k])<1e-13){if(abs(x)>=r){lo=1.;hi=0.;break;}continue;}
  double a1=(-r-x)/v[k],b1=(r-x)/v[k];if(a1>b1)swap(a1,b1);lo=max(lo,a1);hi=min(hi,b1);}
 if(lo<hi && lo<dhi && hi>dlo){if(lo<dlo && hi>dhi)return 0;g.push_back({lo-1e-8,hi+1e-8});}
 }}sort(g.begin(),g.end());double x=dlo;for(auto [l,h]:g){if(l>x){*out=(x+min(dhi,l))/2;return 1;}x=max(x,h);if(x>dhi)return 0;}if(x>dhi)return 0;*out=(x+dhi)/2;return 1;}
