#include <bits/stdc++.h>
using namespace std;
struct P {double x,y,a;};
struct Box {double xl,xh,yl,yh;};
struct Event {double x;int a,b,tag;};
struct Hit {int n=0;double x=0,y=0,t=0;};
struct Stats {int eval=0,nodes=0,unresolved=0,max_upper=0;};
static constexpr double PI=3.141592653589793238462643383279502884;
static constexpr double pad=8.e-7;
static constexpr double outward=8.e-8;
struct Seg {
 int N; vector<int> t,lazy,ix;
 Seg(int n):N(n),t(4*n),lazy(4*n),ix(4*n){build(1,0,n-1);}
 void build(int p,int l,int r){
  if(l==r){ix[p]=l;return;}
  int m=(l+r)/2;build(p*2,l,m);build(p*2+1,m+1,r);ix[p]=ix[p*2];
 }
 void add(int p,int l,int r,int a,int b,int z){
  if(a<=l&&r<=b){t[p]+=z;lazy[p]+=z;return;}
  int m=(l+r)/2;
  if(a<=m)add(p*2,l,m,a,b,z);
  if(b>m)add(p*2+1,m+1,r,a,b,z);
  int c=(t[p*2]>=t[p*2+1]?p*2:p*2+1);t[p]=t[c]+lazy[p];ix[p]=ix[c];
 }
};
Hit eval(const vector<P>& P0,double L,double th,double arc){
 double c=cos(th),s=sin(th);
 vector<Box> R;vector<double> Y;
 for(auto p:P0){
  double z=0.5*(abs(cos(p.a+th))+abs(sin(p.a+th)));
  double x=c*p.x-s*p.y,y=s*p.x+c*p.y;
  // Every corner moves by at most R_i*arc, via chord vs arc length.
  double e=arc>0 ? (hypot(p.x,p.y)+sqrt(.5))*arc+outward : -pad;
  R.push_back({x+z-L-e,x-z+e,y+z-L-e,y-z+e});Y.push_back(R.back().yl);
 }
 sort(Y.begin(),Y.end());Y.erase(unique(Y.begin(),Y.end()),Y.end());
 vector<Event> E;E.reserve(R.size()*2);
 for(auto r:R){
  int i=lower_bound(Y.begin(),Y.end(),r.yl)-Y.begin();
  int j=upper_bound(Y.begin(),Y.end(),r.yh)-Y.begin()-1;
  if(i<=j&&r.xl<=r.xh){E.push_back({r.xl,i,j,1});E.push_back({r.xh,i,j,-1});}
 }
 sort(E.begin(),E.end(),[](auto p,auto q){return (p.x==q.x)?p.tag>q.tag:p.x<q.x;});
 Seg F(Y.size());Hit out;out.t=th;
 for(auto e:E){
  F.add(1,0,Y.size()-1,e.a,e.b,e.tag);
  if(F.t[1]>out.n){out.n=F.t[1];out.x=e.x;out.y=Y[F.ix[1]];}
 }
 return out;
}
static constexpr int steps=90;
// An angle tree proves a cap below goal only if every interval is cut.
void split(const vector<P>&P0,double L,double lo,double hi,int goal,Hit& best,Stats& st){
 double mid=(lo+hi)*.5;
 auto b=eval(P0,L,mid,(hi-lo)*.5);++st.nodes;
 if(b.n<goal)return;
 if(hi-lo<PI/(180.*4096.)||st.nodes>3000){
   st.unresolved++;st.max_upper=max(st.max_upper,b.n);return;
 }
 auto c=eval(P0,L,mid,0.);++st.eval;
 if(c.n>best.n)best=c;
 if(best.n>=goal){st.unresolved++;st.max_upper=max(st.max_upper,b.n);return;}
 split(P0,L,lo,mid,goal,best,st);
 split(P0,L,mid,hi,goal,best,st);
}
int main(int argc,char**argv){
 if(argc<2)return 2;
 ifstream in(argv[1]);int G;in>>G;
 cout<<setprecision(17);
 for(int j=0;j<G;j++){
  int label,n;in>>label>>n;vector<P>P0(n);for(auto&p:P0)in>>p.x>>p.y>>p.a;
  for(double L:{7.99995,7.98}){
   auto base=eval(P0,L,0.,0.);Hit best=base;Stats st;
   for(int k=1;k<steps;k++){
    auto p=eval(P0,L,k*(PI/2)/steps,0.);++st.eval;
    if(p.n>best.n)best=p;
   }
   if(best.n<56){
    for(int k=0;k<steps;k++){
      split(P0,L,k*(PI/2)/steps,(k+1)*(PI/2)/steps,56,best,st);
      if(best.n>=56){if(k+1<steps)st.unresolved+=steps-k-1;break;}
    }
   } else st.unresolved=steps;
   cout<<label<<' '<<n<<' '<<L<<' '<<base.n<<' '<<best.n<<' '<<best.x<<' '<<best.y<<' '
       <<best.t<<' '<<st.eval<<' '<<st.nodes<<' '<<st.unresolved<<' '<<st.max_upper<<'\n';
  }
  if(j%40==0)cerr<<"donor "<<j<<'/'<<G<<'\n';
 }
}
