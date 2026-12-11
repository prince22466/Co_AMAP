#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
using std::vector;
const double PI=3.14159265358979323846, PAD=1.5e-7;
struct V {double x,y;};
inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y};}inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y};}inline V operator*(V a,double d){return {a.x*d,a.y*d};}inline double dot(V a,V b){return a.x*b.x+a.y*b.y;}
inline V perp(V v){return {-v.y,v.x};}inline double norm(V a){return std::hypot(a.x,a.y);}inline V rot(V a,double t){double c=std::cos(t),s=std::sin(t);return {a.x*c-a.y*s,a.x*s+a.y*c};}
struct Q{V p;double a;};inline V uv(const Q&q){return {std::cos(q.a),std::sin(q.a)};}inline double h(const Q&q,V d){V u=uv(q);return .5*(std::abs(dot(u,d))+std::abs(dot(perp(u),d)));}
inline void verts(const Q&q,V*x){V u=uv(q)*.5,v=perp(u);x[0]=q.p-u-v;x[1]=q.p+u-v;x[2]=q.p+u+v;x[3]=q.p-u+v;}
inline Q move(Q q,V o,double a){return {o+rot(q.p-o,a),q.a+a};}
inline double span(vector<Q>&q,bool center){double low[2]={1e20,1e20},high[2]={-1e20,-1e20};for(Q x:q){double hv=h(x,{1,0});low[0]=std::min(low[0],x.p.x-hv);high[0]=std::max(high[0],x.p.x+hv);low[1]=std::min(low[1],x.p.y-hv);high[1]=std::max(high[1],x.p.y+hv);}if(center){V d={(low[0]+high[0])/2,(low[1]+high[1])/2};for(Q& x:q)x.p=x.p-d;}return std::max(high[0]-low[0],high[1]-low[1]);}
// Signed angle magnitude until a moving vertex crosses inward over the bounded side of a fixed polygon.
// Only the descending root is relevant to first interior entry. Lines of BOTH polygon vertex sets are tested.
inline double root(V x,V o,V n,double line,int dir,double top){V r=x-o;double a=dot(r,n),b=dir*dot(perp(r),n),c=line-dot(o,n),z=std::hypot(a,b);if(z<1e-14||std::abs(c)>z+3e-13)return top;double ang=std::atan2(b,a)+std::acos(std::max(-1.,std::min(1.,c/z)));if(ang < -2e-12)ang+=2*PI;if(ang>2*PI-2e-12)ang=0;if(ang<0)ang=0;return ang<top?ang:top;}
inline double against(const V*X,V o,int dir,Q b,double best){V v=uv(b);for(V normal:{v,perp(v),v*(-1),perp(v)*(-1)}){double l=dot(b.p,normal)+.5;V tan=perp(normal);for(int k=0;k<4;k++){double t=root(X[k],o,normal,l,dir,best);if(t>=best)continue;V w=o+rot(X[k]-o,t*dir);if(std::abs(dot(w-b.p,tan))<=.5+2e-11)best=t;}}return best;}
struct Hit{double t;int j;};
inline Hit event(const vector<Q>&q,int i,V o,int d,double cap,double H){Q a=q[i];V x[4];verts(a,x);Hit g{cap,-2};double reach=(norm(a.p-o)+.71)*cap;
 for(int k=0;k<4;k++)for(V n:{V{1,0},{-1,0},{0,1},{0,-1}}){double t=root(x[k],o,n,-H/2,d,g.t);if(t<g.t)g={t,-1};}
 for(int j=0;j<int(q.size());j++)if(i!=j){const Q&b=q[j];if(norm(b.p-a.p)>1.415+reach)continue;double t=against(x,o,d,b,g.t);V y[4];verts(b,y);t=against(y,o,-d,a,t);if(t<g.t)g={t,j};}return g;}
// Independent swept-arc enclosure: each rotated vertex lies within R*dtheta^2/8
// of its endpoint chord. Bound projections of the two ENDPOINT SQUARES onto each fixed test axis,
// adding that isotropic sagitta and a floating-point guard. If a pair cannot be separated, bisect.
struct Audit{int intervals=0,depth=0;};
bool sweep(const vector<Q>&q,int i,V o,int dir,double l,double r,double H,int dep,Audit&a){
 a.intervals++;a.depth=std::max(a.depth,dep);Q first=move(q[i],o,dir*l),last=move(q[i],o,dir*r);double rad=norm(q[i].p-o)+.708,marg=rad*(r-l)*(r-l)/8+1e-12;bool ok=true;
 for(V u:{V{1,0},{0,1}}){double ha=h(first,u),hb=h(last,u);if(std::max(std::abs(dot(first.p,u))+ha,std::abs(dot(last.p,u))+hb)+marg>=H/2)ok=false;}
 if(ok)for(int j=0;j<int(q.size());j++)if(j!=i){Q st=q[j];if(norm(st.p-first.p)>1.415+rad*(r-l)+1e-11)continue;bool separated=false;V ua=uv(first),ub=uv(last),uc=uv(st);
  for(V ax:{uc,perp(uc),ua,perp(ua),ub,perp(ub)}){double c=dot(first.p-st.p,ax),d=dot(last.p-st.p,ax),ha=h(first,ax),hb=h(last,ax),hc=h(st,ax);if(std::min(c-ha,d-hb)>hc+marg||std::max(c+ha,d+hb)<-hc-marg){separated=true;break;}}
  if(!separated){ok=false;break;}
 }
 if(ok)return true;if(dep>=17||r-l<1e-12)return false;double m=(l+r)/2;return sweep(q,i,o,dir,l,m,H,dep+1,a)&&sweep(q,i,o,dir,m,r,H,dep+1,a);
}
extern "C" void teststep(const Q*p,int n,int i,double ox,double oy,int d,double cap,double H,double*out){vector<Q> q(p,p+n);V o{ox,oy};auto z=event(q,i,o,d,cap,H);double t=std::max(0.,z.t-(z.j==-2?0.:1.8e-7/(norm(q[i].p-o)+.708)));Audit a;bool ok=sweep(q,i,o,d,0,t,H,0,a);out[0]=z.t;out[1]=z.j;out[2]=t;out[3]=ok;out[4]=a.intervals;out[5]=a.depth;}
struct Rng{uint64_t st;double u(){st^=st>>12;st^=st<<25;st^=st>>27;return ((st*2685821657736338717ULL)>>11)*(1./9007199254740992.);}};
// A similarity on CENTERS only with a constant bearing leaves the best four SAT axes unchanged.
// Choose the minimal safe contraction factor across all pair inequalities; the full linear path
// is legal whenever both endpoints are at or outside the prescribed pair margin.
double compact(vector<Q>&q){double f=0;for(int i=0;i<int(q.size());i++)for(int j=0;j<i;j++){V d=q[i].p-q[j].p,ui=uv(q[i]),uj=uv(q[j]);double best=0;for(V u:{ui,perp(ui),uj,perp(uj)})best=std::max(best,std::abs(dot(d,u)));double h=(1+std::abs(dot(ui,uj))+std::abs(dot(ui,perp(uj))))*.5;f=std::max(f,(h+PAD*2)/best);}if(f<1.)for(auto&t:q)t.p=t.p*f;return std::min(f,1.);}
extern "C" void run(const Q*initial,int n,uint64_t seed,int lift,int queries,Q*result,double*stats,double*tr,int ntr){
 Rng rng{seed};vector<Q> q(initial,initial+n),best=q;double L=span(q,true),bst=L,H=L+.08;int active=-1,sign=0;V pivot{0,0};double keptcap=0;int transferred=0,two=0,streak=0,hit=0,wall=0,rejected=0,moved=0,ns=0,sumsplit=0,depth=0,cert=0;double path=0;best=q;
 for(int k=0;k<queries;k++){
  int i=int(rng.u()*n),d=(rng.u()<.5)?-1:1;double ang=2*PI*rng.u(),rr=.35+3.65*rng.u();double cap=(.05+.43*rng.u())/(rr+.708);V O=q[i].p+V{rr*std::cos(ang),rr*std::sin(ang)};bool use=lift&&active>=0&&(k%4);
  if(use){i=active;O=pivot;d=sign;cap=keptcap;transferred++;}else streak=0;
  auto g=event(q,i,O,d,cap,H);double back=(g.j==-2)?0.:1.8e-7/(norm(q[i].p-O)+.708);double t=std::max(0.,g.t-back);Audit u;bool good=true;
  if(t>1e-14){good=sweep(q,i,O,d,0,t,H,0,u);sumsplit+=u.intervals;depth=std::max(depth,u.depth);if(good){path+=(norm(q[i].p-O)+.708)*t;q[i]=move(q[i],O,d*t);cert++;}else rejected++;}
  if(good&&t>1e-4){moved++;}if(g.j==-1)wall++;if(g.j>=0)hit++;
  if(use&&good&&t>.001){if(++streak>=2)two++;}else if(!use||!good||t<=.001)streak=0;
  active=good?g.j:-1;pivot=O;sign=d;keptcap=cap;
  if(k%4==3){
   // Recentering is a coordinate-frame translation, not a relative move. An initially
   // centered minimum box with old H always contains the uniformly re-centered state.
   span(q,true);compact(q);L=span(q,true);if(L<bst){bst=L;best=q;}
   double f=double(k)/queries;double slack=.10*(1-f)+.008;
   H=std::max(bst+slack,L+2*PAD);active=-1;streak=0;
  }
  if(k%256==255&&ns<ntr){tr[ns*3]=k+1;tr[ns*3+1]=bst;tr[ns*3+2]=H;ns++;}
 }
 memcpy(result,best.data(),sizeof(Q)*n);double o[]={bst,double(queries),double(hit),double(wall),double(transferred),double(two),double(rejected),double(moved),path,double(sumsplit),double(depth),double(cert),double(ns)};memcpy(stats,o,sizeof(o));
}
