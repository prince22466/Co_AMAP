#include <algorithm>
#include <array>
#include <cassert>
#include <vector>
#include <cstdint>
#include <cstdio>
#ifdef NDEBUG
#error Enable assertions to replay the split-panel certificate.
#endif
using namespace std;
constexpr int M=1000000;
int W,F[2],H,K;
inline int floorM(int x){assert(x>-50*M&&x<50*M);return (x+50*M)/M-50;}
struct R {int s,t,d,e;}; // s<=X+Y<=t and d<=X-Y<=e
struct Line {int l,r,loss;};
struct Rows {int start=9,n=0,loss=0;Line a[9];};
struct Tab{R r; Rows f[4];int mk[4]={};};
Tab make(R u,int h) {
 Tab o{};o.r=u;
 assert(0<=u.s && u.s<=u.t && u.t<=2*M && 0<=u.d && u.d<=u.e && u.e<=M);
 for(int k=0;k<4;k++){
   auto &b=o.f[k];
   int v=k<2?u.d:-u.e,w=k<2?u.e:-u.d;
   // The interval rectangle (s,d) intersection has a connected
   // cross-section on every active line; its entire projection is in [-5,6].
   for(int i=-6;i<=6;i++){
      int z=i*M+F[k&1];
      int l=max(u.t-z-h,z+w-H),r=min(u.s-z+h,z+v+H);
      if(l>=r)continue;
      if(!b.n)b.start=i;
      assert(i==b.start+b.n&&b.n<9);
      int c=17-floorM(l)-floorM(W-r);
      if(k<2)for(int j=0;j<2;j++)o.mk[2*k+j]+=floorM(r-F[j]-1)-floorM(l-F[j]);
      b.a[b.n++]={l,r,c};b.loss+=c;
   }
 }
 return o;
}
int joint(const Rows&A,const Rows&B,int u,int v){
 int n=A.loss+B.loss;
 for(int i=max(A.start,B.start+u);i<min(A.start+A.n,B.start+u+B.n);i++){
   auto a=A.a[i-A.start],b=B.a[i-B.start-u];
   if(v<0)swap(a,b);
   // The missing shift parallel to this line cancels in the floor sum.
   n-=17-floorM(b.l)-floorM(W-a.r)+floorM(b.l-a.r);
 }
 return n;
}
struct Summary{
  int m=1000,t=1000,total=1000,paired=1000,U5=1000,U291=1000,t49=1000;
  long long trials=0,ties=0;
  void add(int i,int j,int p,int q,const array<int,4>& z){
    const int L=max(max(i,j),max(p,q));
    const int T=max(max(z[0]+j+q,z[1]+j+p),max(z[2]+i+q,z[3]+i+p));
    assert(L>0&&L<=100&&T>0&&T<=300);
    trials++;
    if(L==49){ties++;t49=min(t49,T);}
    m=min(m,L);t=min(t,T);
    paired=min(paired,max(i+j,p+q));total=min(total,i+j+p+q);
    // Store minimum obstruction; upper bounds recovered by negation.
    U5=min(U5,-min(289-L,(867-T-5)/3));
    U291=min(U291,-min(289-L,(867-T-246)/2));
  }
  void report(const char* label)const{
    printf("%s %lld %d %d %d %d %lld %d %d %d\n",label,trials,m,t,total,paired,ties,t49,-U5,-U291);
  }
} both,disjoint;
long long refine=0,dead=0,extra_check=0,triple=0,base=0;
void pinpoint(Tab const&A,Tab const&B,int x,int y,int v,int depth) {
    int i=joint(A.f[0],B.f[0],y,1),j=joint(A.f[1],B.f[1],y,1),
        p=joint(A.f[2],B.f[2],x,1-2*v),q=joint(A.f[3],B.f[3],x,1-2*v);
    array<int,4> mk{};for(int u=0;u<4;u++)mk[u]=A.mk[u]+B.mk[u];
    int L=max(max(i,j),max(p,q)),T=max(max(mk[0]+j+q,mk[1]+j+p),max(mk[2]+i+q,mk[3]+i+p));
    if(L>=50){base++;return;}
    if(T>=143){triple++;return;}
    const int f0=F[0],f1=F[1];
    for(int t=1;t<=11;t+=2){
        F[0]=f0+(f1-f0)*t/12;F[1]=f0+(f1-f0)*(12-t)/12;
        auto D=make(A.r,H),E=make(B.r,K);
        L=max(L,max(joint(D.f[0],E.f[0],y,1),joint(D.f[2],E.f[2],x,1-2*v)));
    }
    F[0]=f0;F[1]=f1;
    if(L>=50){extra_check++;return;}
    refine++;
    R a=A.r,b=B.r;
    if(!depth){
       if(!dead++)printf("UNRESOLVED L=%d T=%d pairs=%d,%d;%d,%d Mk=%d,%d;%d,%d bounds=[%d,%d,%d,%d]/[%d,%d,%d,%d] shifts=%d,%d,%d\n",L,T,i,j,p,q,mk[0],mk[1],mk[2],mk[3],a.s,a.t,a.d,a.e,b.s,b.t,b.d,b.e,x,y,v);
       return;
    }
    int dim[]={a.t-a.s,a.e-a.d,b.t-b.s,b.e-b.d};
    int k=max_element(dim,dim+4)-dim;
    int *s[]={&a.s,&a.d,&b.s,&b.d},*t[]={&a.t,&a.e,&b.t,&b.e};
    int mid=(*s[k]+*t[k])/2, hi=*t[k];
    *t[k]=mid;pinpoint(make(a,H),make(b,K),x,y,v,depth-1);
    *t[k]=hi;*s[k]=mid;pinpoint(make(a,H),make(b,K),x,y,v,depth-1);
}
void scan(Tab const&A,Tab const&B){
 const auto a=A.r,b=B.r;
 array<int,4> mk{};for(int u=0;u<4;u++)mk[u]=A.mk[u]+B.mk[u];
 // If projections are disjoint in both x and y, there are no shared rows.
 disjoint.add(A.f[0].loss+B.f[0].loss,A.f[1].loss+B.f[1].loss,
              A.f[2].loss+B.f[2].loss,A.f[3].loss+B.f[3].loss,mk);
 // Joint losses before/after each possible perpendicular shift.
 int L[27][2],R[2][14][2];
 for(int y=-13;y<=13;y++)for(int k=0;k<2;k++)
    L[y+13][k]=joint(A.f[k],B.f[k],y,1);
 for(int v=0;v<2;v++)for(int x=1;x<=13;x++)for(int k=0;k<2;k++)
    R[v][x][k]=joint(A.f[k+2],B.f[k+2],x,1-2*v);
 for(int x=1;x<=13;x++)for(int y=-13;y<=13;y++)for(int v=0;v<2;v++){
    // v=0: B is beyond A in s; v=1: B is beyond A in d.
    if(v==0&&((x+y)*M+b.t-a.s<H+K||(x-y)*M+b.e-a.d<0))continue;
    if(v==1&&((x-y)*M+b.e-a.d<2*H||(x+y)*M+b.t-a.s<0))continue;
    if(max(max(L[y+13][0],L[y+13][1]),max(R[v][x][0],R[v][x][1]))<50)pinpoint(A,B,x,y,v,12);
    both.add(L[y+13][0],L[y+13][1],R[v][x][0],R[v][x][1],mk);
 }
}
int main(){
 assert(scanf("%d%d%d%d%d",&W,&F[0],&F[1],&H,&K)==5);
 assert(17*M<W&&W<18*M&&W-17*M<F[0]&&F[0]<F[1]&&F[1]<M);
 assert(3500000<H&&H<3540000&&2800000<K&&K<2830000);
 vector<Tab> v[2];
 for(int k=0;k<2;k++){
    int n;assert(scanf("%d",&n)==1);
    for(int i=0;i<n;i++){
      R r;assert(scanf("%d%d%d%d",&r.s,&r.t,&r.d,&r.e)==4);
      v[k].push_back(make(r,k==0?H:K));
    }
 }
 for(const auto&A:v[0])for(const auto&B:v[1])scan(A,B);
 assert(dead==0&&base+triple+extra_check==both.ties+refine);
 printf("refine %lld %lld %lld %lld %lld\n",refine,dead,base,triple,extra_check);
 both.report("joint");disjoint.report("separate");
}

