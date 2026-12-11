#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
using namespace std;
struct P {double x,y,a;};
struct V {double x,y;};
const double pi=acos(-1.),pad=2e-7;
double h(double a){return .5*(abs(cos(a))+abs(sin(a)));}
double H(double a,double b){if(a>b)swap(a,b);double k=ceil((a-pi/4)/(pi/2));if(pi/4+k*pi/2<=b)return sqrt(.5);return max(h(a),h(b));}
V dir(double a){return {cos(a),sin(a)};}
double proj(V d,V u){return d.x*u.x+d.y*u.y;}
double wall(P c,double L){return min({c.x,c.y,L-c.x,L-c.y});}
double rcap(P c,P p){double b=h(c.a-p.a);V d{c.x-p.x,c.y-p.y},u=dir(c.a),v=dir(p.a);return max(2*(max(abs(proj(d,u)),abs(d.x*u.y-d.y*u.x))-b),(max(abs(proj(d,v)),abs(d.x*v.y-d.y*v.x))-.5)/b);}
double cap(P c,P*p,int n,double L){double s=min(1.13,wall(c,L)/h(c.a));
 for(int i=0;i<n;++i){V d{c.x-p[i].x,c.y-p[i].y};if(d.x*d.x+d.y*d.y<=2.4)s=min(s,rcap(c,p[i]));}return s;}
extern "C" void scores(P*p,int n,double L,P*q,int m,double*r){for(int j=0;j<m;j++)r[j]=cap(q[j],p,n,L);}
extern "C" double move(P*p,int n,double L,int k,double rot,double a){
 P v=p[k];double b=v.a+rot,rad=H(v.a,b);if(wall(v,L)<rad+pad)return -1;
 if(rot){for(int j=0;j<n;j++){P t=p[j];V d{v.x-t.x,v.y-t.y};if(k==j||d.x*d.x+d.y*d.y>2.00001)continue;bool ok=false;
 for(double z:{t.a,v.a,(v.a+b)/2,b}){for(int kk=0;kk<2;kk++){double ang=z+kk*pi/2;V u=dir(ang);if(abs(proj(d,u))>=H(v.a-ang,b-ang)+h(t.a-ang)+pad)ok=true;}}
 if(!ok)return -1.;}}
 v.a=b;V d=dir(a);double m=1.65,w=h(b)+pad;for(int s=0;s<2;s++){double dv=s?d.y:d.x,xx=s?v.y:v.x;if(dv>1e-10)m=min(m,(L-w-xx)/dv);else if(dv< -1e-10)m=min(m,(w-xx)/dv);}
 for(int j=0;j<n;j++){P t=p[j];V del{v.x-t.x,v.y-t.y};if(k==j||del.x*del.x+del.y*del.y>10.)continue;double lo=-1e30,hi=1e30;bool inter=true;
 for(double z:{v.a,t.a})for(double dz:{0.,pi/2}){V u=dir(z+dz);double H=.5+h(v.a-t.a)+pad,x=proj(del,u),y=proj(d,u);
 if(abs(y)<1e-13){if(abs(x)>=H)inter=false;}else{double l=(-H-x)/y,r=(H-x)/y;if(l>r)swap(l,r);lo=max(lo,l);hi=min(hi,r);}}
 if(inter && lo<hi-1e-12 && hi>1e-10 && lo<m)m=min(m,max(0.,lo));}
 return m>0?m:0.;
}
extern "C" double refine(P*p,int n,double L,P*in,double rad){
 P c=*in;vector<P> loc;for(int j=0;j<n;j++)if(hypot(p[j].x-c.x,p[j].y-c.y)<2.5+rad)loc.push_back(p[j]);double best=cap(c,loc.data(),(int)loc.size(),L);
 for(double st:{.12,.055,.022,.008,.003,.001,.0003,.00008,.00002})for(int rep=0;rep<4;rep++){P by=c;double old=best;
 for(int k=0;k<10;k++){P w=c;if(k<8){w.x+=st*cos(k*pi/4);w.y+=st*sin(k*pi/4);}else w.a+=(k==8?1:-1)*st;if(hypot(w.x-in->x,w.y-in->y)>rad)continue;
 double a=cap(w,loc.data(),(int)loc.size(),L);if(a>best+1e-12)best=a,by=w;}
 c=by;if(old==best)break;}*in=c;return best;
}
