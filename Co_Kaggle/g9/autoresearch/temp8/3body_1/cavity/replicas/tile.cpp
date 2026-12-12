#include <cmath>
#include <vector>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <cstdint>
#include <cstdio>
using std::vector;using std::array;
struct Pt{double x,y;};
inline Pt add(Pt a,Pt b){return {a.x+b.x,a.y+b.y};}inline Pt sub(Pt a,Pt b){return {a.x-b.x,a.y-b.y};}inline Pt mul(Pt a,double c){return {c*a.x,c*a.y};}inline double dot(Pt a,Pt b){return a.x*b.x+a.y*b.y;}
typedef array<Pt,4> Quad;
const Quad T={Pt{-.5,-.5},{.5,-.5},{.5,.5},{-.5,.5}};
struct Moment{int n=0;double x=0,y=0,xx=0,xy=0,yy=0;};
struct Plane{double val=1e20,t;Pt u;};
inline void fixedline(const Quad&a,const Quad&b,Pt u,Plane&best){
  // Optimal intercept of this oriented separating line = mean of the active projections.
  struct S{double p;int sign;};S vals[8];double sum=0;int num=4;
  for(int j=0;j<4;j++){double p=dot(a[j],u);vals[j]={p,1};sum+=p;vals[j+4]={dot(b[j],u),-1};}
  std::sort(vals,vals+8,[](S a,S b){return a.p<b.p;});double t=0;
  for(int j=0;j<8;j++){t=num?sum/num:vals[j].p;if(t<=vals[j].p+1e-14)break;sum-=vals[j].p*vals[j].sign;num-=vals[j].sign;if(j==7)t=sum/std::max(1,num);}
  double f=0;for(auto v:vals){double e=(v.p-t)*v.sign;if(e>0)f+=e*e;}if(f<best.val)best={f,t,u};
}
inline void moments(const Quad&a,Moment*m){
  m[0]=Moment();for(int k=1;k<16;k++){int t=__builtin_ctz(k);m[k]=m[k&(k-1)];Moment& z=m[k];Pt p=a[t];z.n++;z.x+=p.x;z.y+=p.y;z.xx+=p.x*p.x;z.xy+=p.x*p.y;z.yy+=p.y*p.y;}
}
inline bool ext(const Quad&a,const Quad&b,Pt v,double&gap,Pt&u){
 // Any positive witness is safe even if replica vertices have crossed in polygon order.
 double m=dot(v,v);if(m<1e-23)return false;v=mul(v,1/sqrt(m));
 double lo=dot(a[0],v),hi=lo,lb=dot(b[0],v),hb=lb;
 for(int k=1;k<4;k++){double x=dot(a[k],v),y=dot(b[k],v);lo=std::min(lo,x);hi=std::max(hi,x);lb=std::min(lb,y);hb=std::max(hb,y);}
 if(lo-hb>lb-hi){v=mul(v,-1);lb=lo;hi=hb;}
 double g=lb-hi;if(g>gap){gap=g;u=v;}return g>=-2e-14;
}
double divide(const Quad&A,const Quad&B,Quad&outA,Quad&outB){
 outA=A;outB=B;double gap=-1e30;Pt seed{1,0};
 if(ext(A,B,{1,0},gap,seed)||ext(A,B,{0,1},gap,seed))return 0.;
 for(int diag=0;diag<2;diag++)for(auto q:{&A,&B})for(int k=0;k<(diag?2:4);k++){Pt v=sub((*q)[(k+1+diag)%4],(*q)[k]);if(ext(A,B,{-v.y,v.x},gap,seed))return 0.;}
 // Recenter before computing moments to avoid cancellation at large absolute coordinates.
 Pt org=A[0];Quad a,b;for(int k=0;k<4;k++){a[k]=sub(A[k],org);b[k]=sub(B[k],org);}
 Plane best;fixedline(a,b,seed,best);
 Moment ma[16],mb[16];moments(a,ma);moments(b,mb);
 for(int i=1;i<16;i++)for(int j=1;j<16;j++){
  const auto&x=ma[i];const auto&y=mb[j];int n=x.n+y.n;double tx=x.x+y.x,ty=x.y+y.y,xc=tx/n,yc=ty/n;
  double xx=x.xx+y.xx-tx*xc,xy=x.xy+y.xy-tx*yc,yy=x.yy+y.yy-ty*yc;
  // Eigenvalue test conservatively prunes directions that cannot beat the input feasible line.
  double cut=best.val+2e-13;if(xx>=cut&&yy>=cut&&(xx-cut)*(yy-cut)>=xy*xy+1e-16)continue;
  double d=xx-yy,rad=sqrt(d*d+4*xy*xy);double ev=.5*(xx+yy-rad);if(ev>best.val+2e-12)continue;
  Pt u=(xx>=yy)?Pt{-2*xy,xx-yy+rad}:Pt{yy-xx+rad,-2*xy};double norm=hypot(u.x,u.y);
  if(norm<1e-15){
   // Isotropic active covariance. A minimizing cone may have only rays on
   // which one active/inactive vertex lies on the support plane; test them.
   for(auto q:{&a,&b})for(Pt p:*q){Pt v={yc-p.y,p.x-xc};double s=hypot(v.x,v.y);if(s<1e-14)continue;v=mul(v,1/s);fixedline(a,b,v,best);fixedline(a,b,mul(v,-1),best);}continue;
  }
  u=mul(u,1/norm);double t=xc*u.x+yc*u.y;bool plus=true,minus=true;
  for(int k=0;k<4&&(plus||minus);k++){
   double e=(dot(a[k],u)-t)*((i>>k&1)?1:-1),f=(t-dot(b[k],u))*((j>>k&1)?1:-1);
   if(std::min(e,f)<-2e-11)plus=false;if(std::max(e,f)>2e-11)minus=false;
  }
  if(plus||minus){if(!plus){u=mul(u,-1);t=-t;}double v=0;for(int k=0;k<4;k++){double e=std::max(0.,dot(a[k],u)-t),f=std::min(0.,dot(b[k],u)-t);v+=e*e+f*f;}if(v<best.val)best={v,t,u};}
 }
 for(int k=0;k<4;k++){double z=std::max(0.,dot(a[k],best.u)-best.t),v=std::min(0.,dot(b[k],best.u)-best.t);outA[k]=sub(A[k],mul(best.u,z));outB[k]=sub(B[k],mul(best.u,v));}
 return best.val;
}
inline Quad pose(double x,double y,double a){double c=cos(a),s=sin(a);Quad q;for(int k=0;k<4;k++)q[k]={x+c*T[k].x-s*T[k].y,y+s*T[k].x+c*T[k].y};return q;}
inline Quad rigid(const Quad&q,double*out){
 Pt mid{0,0};double dot0=0,cross=0;for(int k=0;k<4;k++){mid=add(mid,q[k]);dot0+=dot(T[k],q[k]);cross+=T[k].x*q[k].y-T[k].y*q[k].x;}mid=mul(mid,.25);double a=atan2(cross,dot0);out[0]=mid.x;out[1]=mid.y;out[2]=a;return pose(mid.x,mid.y,a);
}
extern "C" double testpair(const double*ab,double*out){Quad a,b,c,d;memcpy(&a,ab,64);memcpy(&b,ab+8,64);double v=divide(a,b,c,d);memcpy(out,&c,64);memcpy(out+8,&d,64);return v;}
extern "C" void testrigid(const double*ab,double*out){Quad a;memcpy(&a,ab,64);rigid(a,out);}
struct Edge{int i,j;double wt;Quad a,b,da,db;};
struct Stat{double mx,wm,sm;int coll;};
Stat valid(const vector<double>&p,double L){
 int n=p.size()/3;vector<Pt> uv(n);Stat st{0,0,0,0};
 for(int i=0;i<n;i++){double c=cos(p[3*i+2]),s=sin(p[3*i+2]);uv[i]={c,s};double h=(fabs(c)+fabs(s))*.5;for(int d=0;d<2;d++){double e=std::max(0.,fabs(p[3*i+d])+h-L*.5);st.wm=std::max(st.wm,e);st.sm+=2*e*e;}}
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
  Pt d={p[3*i]-p[3*j],p[3*i+1]-p[3*j+1]};if(dot(d,d)>2.00001)continue;double c=dot(uv[i],uv[j]),s=uv[i].x*uv[j].y-uv[i].y*uv[j].x;double H=(1+fabs(c)+fabs(s))*.5;
  double sep=0;for(auto u:{uv[i],uv[j]})sep=std::max({sep,fabs(dot(d,u)),fabs(-d.x*u.y+d.y*u.x)});double e=std::max(0.,H-sep);st.mx=std::max(st.mx,e);st.sm+=e*e;st.coll+=e>1e-8;
 }return st;
}
extern "C" void iterate_schedule(const double*init,int n,double goal,double start,double portion,int mode,double beta,int steps,double tol,double*pout,double*summary,double*trace,int trace_len){
 vector<double> p(init,init+3*n),best(p);vector<Quad> q(n),ws(n),wd(n),v(n);vector<std::uint8_t> incl(n*n);vector<double> W(n);vector<Edge> ed;for(int i=0;i<n;i++)q[i]=ws[i]=pose(p[3*i],p[3*i+1],p[3*i+2]);Stat rec=valid(p,goal);double bestLoss=rec.sm+.5*(rec.mx*rec.mx+rec.wm*rec.wm),Err=1e9,max_dis=0.;int bi=0,iT=0,it=0,cp=0;
 auto fresh=[&](){for(int i=0;i<n;i++)for(int j=0;j<i;j++){
  double dx=p[3*i]-p[3*j],dy=p[3*i+1]-p[3*j+1],d=dx*dx+dy*dy;
  if(!incl[i*n+j]&&(n<=32||d<2.10*2.10)){incl[i*n+j]=1;ed.push_back({i,j,1.,q[i],q[j]});}
 }
 for(auto&e:ed){int i=e.i,j=e.j;double dx=p[3*i]-p[3*j],dy=p[3*i+1]-p[3*j+1],d=dx*dx+dy*dy;e.wt=std::max(.015,std::min(1.,std::exp(1.7*(1.55*1.55-d))));}
 };
 double wallW=1.6;
 for(it=0;it<steps;it++){
  double frac=portion>0?std::max(0.,1.-double(it)/std::max(1.,portion*(steps-1))):0.;double L=goal+(start-goal)*frac;
  if(it%32==0)fresh();
  vector<Quad> pc;
  if(mode==2){
   pc.assign(n,Quad{});std::fill(W.begin(),W.end(),wallW);
   for(int i=0;i<n;i++)for(int k=0;k<4;k++)pc[i][k]=mul(ws[i][k],wallW);
   for(auto&e:ed){W[e.i]+=e.wt;W[e.j]+=e.wt;for(int k=0;k<4;k++){pc[e.i][k]=add(pc[e.i][k],mul(e.a[k],e.wt));pc[e.j][k]=add(pc[e.j][k],mul(e.b[k],e.wt));}}
   double po[3];for(int i=0;i<n;i++){for(int k=0;k<4;k++)pc[i][k]=mul(pc[i][k],1./W[i]);pc[i]=rigid(pc[i],po);}
  }
  double gamma=mode==2?1./beta:1.;
  for(int i=0;i<n;i++){W[i]=wallW;for(int k=0;k<4;k++){
   Pt a=ws[i][k],b={std::clamp(a.x,-L*.5,L*.5),std::clamp(a.y,-L*.5,L*.5)};wd[i][k]=b;v[i][k]=mul(mode?sub(mul(b,1+gamma),mul(a,gamma)):b,wallW);
  }}
  for(auto&e:ed){double dv=divide(e.a,e.b,e.da,e.db);cp+=dv>1e-20;W[e.i]+=e.wt;W[e.j]+=e.wt;for(int k=0;k<4;k++){
   v[e.i][k]=add(v[e.i][k],mul(mode?sub(mul(e.da[k],1+gamma),mul(e.a[k],gamma)):e.da[k],e.wt));v[e.j][k]=add(v[e.j][k],mul(mode?sub(mul(e.db[k],1+gamma),mul(e.b[k],gamma)):e.db[k],e.wt));
  }}
  for(int i=0;i<n;i++){for(int k=0;k<4;k++)v[i][k]=mul(v[i][k],1./W[i]);q[i]=rigid(v[i],p.data()+3*i);}
  if(mode==2){
   for(int i=0;i<n;i++)for(int k=0;k<4;k++){Pt x=add(mul(pc[i][k],1-gamma),mul(ws[i][k],gamma));wd[i][k]={std::clamp(x.x,-L*.5,L*.5),std::clamp(x.y,-L*.5,L*.5)};}
   for(auto&e:ed){Quad x,y;for(int k=0;k<4;k++){x[k]=add(mul(pc[e.i][k],1-gamma),mul(e.a[k],gamma));y[k]=add(mul(pc[e.j][k],1-gamma),mul(e.b[k],gamma));}divide(x,y,e.da,e.db);}
  }
  Err=0;for(int i=0;i<n;i++)for(int k=0;k<4;k++){Pt d=sub(q[i][k],wd[i][k]);Err+=wallW*dot(d,d);ws[i][k]=mode?add(ws[i][k],mul(d,beta)):q[i][k];}
  for(auto&e:ed)for(int k=0;k<4;k++){Pt d=sub(q[e.i][k],e.da[k]),w=sub(q[e.j][k],e.db[k]);Err+=e.wt*(dot(d,d)+dot(w,w));e.a[k]=mode?add(e.a[k],mul(d,beta)):q[e.i][k];e.b[k]=mode?add(e.b[k],mul(w,beta)):q[e.j][k];}
  Err=sqrt(Err/(4*n));max_dis=std::max(max_dis,Err);
  if(it%16==0||it==steps-1){
   auto st=valid(p,goal);double f=st.sm+.5*(st.mx*st.mx+st.wm*st.wm);if(f<bestLoss){bestLoss=f;bi=it+1;best=p;rec=st;}
   if(iT<trace_len&&(it%128==0||it==steps-1)){double* t=trace+6*iT++;t[0]=it+1;t[1]=st.mx;t[2]=st.wm;t[3]=st.sm;t[4]=Err;t[5]=ed.size();}
   if(std::max(st.mx,st.wm)<=tol)break;
  }
 }
 std::copy(best.begin(),best.end(),pout);double ans[]={double(std::min(steps,it+1)),double(bi),bestLoss,rec.mx,rec.wm,rec.sm,double(rec.coll),max_dis,double(ed.size()),double(iT),double(cp)};std::copy(ans,ans+11,summary);
}

extern "C" void iterate(const double*init,int n,double L,int mode,double beta,int steps,double tol,double*pout,double*summary,double*trace,int trace_len){iterate_schedule(init,n,L,L,0.,mode,beta,steps,tol,pout,summary,trace,trace_len);}
