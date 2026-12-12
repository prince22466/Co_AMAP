#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cstring>
#include <cstdint>
using std::vector;
constexpr double P=3.14159265358979323846, PAD=1.9e-7;
struct Q{double v[3];};
struct Frame{double x[4],y[4],h;};
inline Frame frame(double a){double c=cos(a),s=sin(a);return {{c,-s,-c,s},{s,c,-s,-c},.5*(fabs(c)+fabs(s))};}
inline double span(const vector<Q>&q,int dim){double lo=1e20,hi=-1e20;for(const Q &t:q){auto f=frame(t.v[2]);lo=std::min(lo,t.v[dim]-f.h);hi=std::max(hi,t.v[dim]+f.h);}return hi-lo;}
struct Pre{int n;vector<Frame> f;vector<double> H;Pre(const vector<Q>&q):n(q.size()),f(n),H(n*n){for(int i=0;i<n;i++)f[i]=frame(q[i].v[2]);for(int i=0;i<n;i++)for(int j=0;j<i;j++){double c=f[i].x[0]*f[j].x[0]+f[i].y[0]*f[j].y[0],s=f[i].x[0]*f[j].y[0]-f[i].y[0]*f[j].x[0];H[i*n+j]=H[j*n+i]=(1+fabs(c)+fabs(s))*.5+PAD;}}};
inline double sep(const Pre&pre,int i,int j,int k,double d,bool box){
 const auto&a=pre.f[i];const auto&b=pre.f[j];if(std::abs(d)>=a.h+b.h+2*PAD)return -1e20;
 if(box)return a.h+b.h+PAD;
 double R=1e20,H=pre.H[i*pre.n+j];for(const auto* z:{&a,&b})for(int t=0;t<4;t++){double x=k?z->y[t]:z->x[t],y=k?z->x[t]:z->y[t];if(x>1e-12)R=std::min(R,(H-y*d)/x);}return R;
}
void sweep(vector<Q>&q,const Pre&pre,const vector<int>&o,int k,bool box){
 int n=q.size();for(int a=0;a<n;a++){int i=o[a];double X=pre.f[i].h+PAD;for(int b=0;b<a;b++){int j=o[b];double d=q[i].v[1-k]-q[j].v[1-k];X=std::max(X,q[j].v[k]+sep(pre,i,j,k,d,box));}q[i].v[k]=X;}
}
extern "C" void decoded(const Q*p,int n,const int*rank,int k,int box,Q*out){vector<Q> q(p,p+n);vector<int> o(rank,rank+n);Pre pre(q);sweep(q,pre,o,k,box);memcpy(out,q.data(),n*sizeof(Q));}
struct Rng{uint64_t st;double u(){st^=st>>12;st^=st<<25;st^=st>>27;return ((st*2685821657736338717ULL)>>11)*(1./9007199254740992.);}};
void sorted(const vector<Q>&p,vector<int>&o,int dim){std::iota(o.begin(),o.end(),0);std::stable_sort(o.begin(),o.end(),[&](int i,int j){return p[i].v[dim]<p[j].v[dim];});}
void change(vector<int>&o,double *u){int n=o.size();int i=int(u[0]*n),j=int(u[1]*n),a=std::min(i,j),b=std::max(i,j);if(u[2]<.34){std::swap(o[i],o[j]);}else if(u[2]<.68){int z=o[i];o.erase(o.begin()+i);o.insert(o.begin()+j,z);}else std::reverse(o.begin()+a,o.begin()+b+1);}
inline double E(const vector<Q>&q,double& L){double a=span(q,0),b=span(q,1);L=std::max(a,b);return L+.045*(a+b);}
extern "C" void run(const Q*p,int n,int mode,int steps,uint64_t seed,Q*out,double*stat){
 Rng rng{seed};vector<Q> init(p,p+n),q=init,best,qbest;vector<int> rank[2]={vector<int>(n),vector<int>(n)},ord[2],rb[2],base[2];for(int d=0;d<2;d++){sorted(q,rank[d],d);base[d]=rank[d];}Pre pi(init);sweep(q,pi,rank[0],0,false);sweep(q,pi,rank[1],1,false);double L,Lbest;double e=E(q,L);Lbest=L;best=q;rb[0]=rank[0];rb[1]=rank[1];int changed=0,accepted=0,act=0,seen=0;double ebst=e;
 for(int k=0;k<steps;k++){
  if(k&&k%512==0){q=best;e=E(q,L);rank[0]=rb[0];rank[1]=rb[1];}
  double u[28];for(double&x:u)x=rng.u();int k0=int(u[0]*2),d0=1-k0;vector<Q>w=q;int nt=1+(u[2]<.34)+(u[3]<.11);
  for(int h=0;h<nt;h++){int i=int(u[4+4*h]*n);double a=u[5+4*h],z=u[6+4*h]-.5,eps=u[7+4*h]-.5;
   w[i].v[d0]+=(u[1]<.28?1.8:.62)*z;
   if(a<.12)w[i].v[2]=0.;else if(a<.21)w[i].v[2]=eps<0?-P/4:P/4;else if(a<.28)w[i].v[2]=eps<0?-.44:.44;else w[i].v[2]+=(u[1]<.33?.84:.19)*eps;
  }
  ord[0]=rank[0];ord[1]=rank[1];int dim=u[17]<.5;bool mutated=u[16]<.32;
  if(mode==1&&mutated){change(ord[dim],u+18);act++;}
  if(mode==2){sorted(w,ord[0],0);sorted(w,ord[1],1);}
  if(mode==0){ord[0]=base[0];ord[1]=base[1];}
  Pre pr(w);sweep(w,pr,ord[k0],k0,false);sweep(w,pr,ord[d0],d0,false);sweep(w,pr,ord[k0],k0,false);sweep(w,pr,ord[d0],d0,false);
  double wid;double ew=E(w,wid);seen+=4;if(wid<Lbest-1e-11){Lbest=wid;best=w;ebst=ew;rb[0]=ord[0];rb[1]=ord[1];}
  double phase=(k%512)/512.;double temp=.100*std::pow(.025,phase)+.0015;if(ew<=e||u[21]<exp(std::min(0.,(e-ew)/temp))){if(mode==1&&mutated&&(ord[0]!=rank[0]||ord[1]!=rank[1]))changed++;accepted++;e=ew;q=w;rank[0]=ord[0];rank[1]=ord[1];}
 }
 memcpy(out,best.data(),n*sizeof(Q));double a[]={Lbest,double(changed),double(accepted),double(act),double(seen),span(best,0),span(best,1)};memcpy(stat,a,sizeof(a));
}
