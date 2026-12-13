#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
// Smooth-branch analytic derivative of twice-oriented polygon SAT witness; ties use
// a valid chosen face and 0 subderivative at material-support cusps.
struct V{double x,y;};
struct Tile{V c;double t;V norm[4];};
double act(double x){return x>1e-12?1.:(x< -1e-12?-1.:0.);}
void support(double c,double s,double z,int md,double &h,double &dh){double x=fabs(c),y=fabs(s),dx=-act(c)*s,dy=act(s)*c;
 if(md){h=.5*(x+y)-z*std::min(x,y);dh=.5*(dx+dy)-z*((x<y-1e-12)?dx:((y<x-1e-12)?dy:(dx+dy)*.5));}
 else{h=.5*(1.-z)*(x+y);dh=.5*(1-z)*(dx+dy);}
}
extern "C" double loss(int n,const double*p,double L,int md,double z,double*g,double*stats){
 const double c45=sqrt(.5);std::vector<Tile>ts(n);memset(g,0,3*n*sizeof(double));double F=0;stats[0]=stats[1]=0;
 for(int i=0;i<n;++i){auto &v=ts[i];v.c={p[3*i],p[3*i+1]};v.t=p[3*i+2];double c=cos(v.t),s=sin(v.t);
 v.norm[0]={c,s};v.norm[1]={-s,c};v.norm[2]={(c-s)*c45,(s+c)*c45};v.norm[3]={-(s+c)*c45,(c-s)*c45};
 double h,dh;support(c,s,z,md,h,dh);for(int k=0;k<2;k++){double x=p[i*3+k],e=fabs(x)+h-L/2;if(e>0){F+=2*e*e;stats[1]=std::max(stats[1],e);g[i*3+k]+=4*e*act(x);g[3*i+2]+=4*e*dh;}}
 }
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
 auto &a=ts[i],&b=ts[j];V d={a.c.x-b.c.x,a.c.y-b.c.y};if(d.x*d.x+d.y*d.y>2.00001)continue;
 double bc=-1e30,go=0,gb=0;V dir{0,0};int own=i,oth=j;
 for(int rot=0;rot<2;rot++){int k=rot?j:i,l=rot?i:j;for(int u=0;u<(md&&z?4:2);u++){
  V v=ts[k].norm[u],w=ts[l].norm[0];double c=v.x*w.x+v.y*w.y,s=v.x*w.y-v.y*w.x,hh,dh;support(c,s,z,md,hh,dh);
  double self=u<2?(.5*(md?1.:1-z)):c45*(1-z);double dot=d.x*v.x+d.y*v.y,sg=dot>=0?1.:-1.,gap=fabs(dot)-self-hh;if(gap>bc){bc=gap;dir={v.x*sg,v.y*sg};go=sg*(-d.x*v.y+d.y*v.x)+dh;gb=-dh;own=k;oth=l;}
 }}
 if(bc<0){double h=2*bc;F+=bc*bc;stats[0]=std::max(stats[0],-bc);g[3*i]+=h*dir.x;g[3*i+1]+=h*dir.y;g[3*j]-=h*dir.x;g[3*j+1]-=h*dir.y;g[3*own+2]+=h*go;g[3*oth+2]+=h*gb;}
 }
 return F;
}
