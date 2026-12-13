// Guaranteed continuous two-arm capacity via disjoint probe gaps.
#include <bits/stdc++.h>
using namespace std;
using ll=long long;
constexpr int M=1000000, H=8265267, Z=999800, P=999790, E=50;
using I=pair<int,int>;
#define lo first
#define hi second
struct Cell{I x,y,t,u,d;};
struct Arm{int m,r;};
struct Rays{int c,s,d;}; // c,s tangent support, d endpoint angle length
// Endpoints are integers on a 10^-6 scale; the domains they bound are continuous.
int width(I v){return v.hi-v.lo;}
I rev(I a){return {-a.hi,-a.lo};}
int root(ll n){int a=sqrt((double)n);while(ll(a)*a>n)a--;while(ll(a+1)*(a+1)<=n)a++;return a;}
int floorq(ll x,int d){return x>=0?x/d:-((-x+d-1)/d);}
int ceilq(ll x,int d){return -floorq(-x,d);}
// Componentwise lower cos/sin, error strictly below 2 units of last place.
Rays cs(int t){int d=root(ll(M)*M+ll(t)*t)+1;int c=ll(M)*M/d,s=ll(M)*t/d;return{c,s,d};}
int axial(I t,int m){return cs(t.hi).c*m;}
// sin(a)*m + cos(a)*r is concave in the angle, so the minimum is at an endpoint.
int both(I t,int m,int r){auto a=cs(t.lo),b=cs(t.hi);return min(a.s*m+a.c*r,b.s*m+b.c*r);}
Arm a,b;
I move(Cell s,int k){
   // k=0 negative x shift magnitude, k=1 positive y shift.
   Rays p=cs(s.t.lo),q=cs(s.t.hi);
   return {floorq(ll(s.d.lo)*(k?q.c:p.s),M),ceilq(ll(s.d.hi)*(k?p.c+2:q.s+2),M)};
}
bool clip(Cell &s,I dx,I dy){
    s.x.hi=min(s.x.hi,H+E-axial(s.t,a.m));s.x.lo=max(s.x.lo,-H-E+both(s.u,b.m,b.r)+dx.lo);
    s.y.lo=max(s.y.lo,-H-E+axial(s.u,b.m)-dy.hi);s.y.hi=min(s.y.hi,H+E-both(s.t,a.m,a.r));
    return width(s.x)>=0&&width(s.y)>=0;
}
// Orthogonal strip in axes (1,t),(-t,1). A tangent to sqrt(1+t^2)
// supplies a common affine lower support. Floor that support at BOTH
// endpoints; any point satisfying both endpoint tests works throughout.
struct Strip{
   I x,y,t;int mg[2],rg[2];
   Strip(I x,I y,I t,Arm a):x(x),y(y),t(t){
      auto r=cs((t.lo+t.hi)/2);
      for(int k=0;k<2;k++){
         int g=r.c+ll(k?t.hi:t.lo)*r.s/M;mg[k]=a.m*g;rg[k]=a.r*g;
      }
   }
   I cut(int k,int h){
      int l=-H,u=H;
      for(int q=0;q<2;q++){
        int v=q?t.hi:t.lo;
        if(!k){
          l=max(l,y.hi+max(ceilq(ll(x.hi-h)*M,v),ceilq(ll(h-x.lo)*v,M)));
          u=min(u,y.lo+min(floorq(ll(x.lo-h+mg[q])*M,v),floorq(ll(h-x.hi)*v,M)+rg[q]));
        }else{
          l=max(l,x.hi+max(ceilq(ll(y.hi-h)*v,M),ceilq(ll(h-y.lo-rg[q])*M,v)));
          u=min(u,x.lo+min(floorq(ll(y.lo-h)*v,M)+mg[q],floorq(ll(h-y.hi)*M,v)));
        }
      }
      return{l,u};
   }
};
int levels[5]={232900,-232900,0,100000,-100000};
int gap(I a,I b,int *pool=nullptr){
  int point=-H,cap=0,n=0;
  if(a>b)swap(a,b);
  for(auto q:{a,b})if(q.lo<q.hi){int len=max(0,q.lo-point);cap+=len/Z;n+=len;point=max(point,q.hi);}
  if(pool)*pool+=(n+H-point)/Z;
  return cap+(H-point)/Z;
}
// A proof at any one phase suffices. Undo the second arm's reflection.
int price(Strip&A,Strip&B,int k,int f,int *pool=nullptr){
  int val=0;
  for(int j=0;j<16;j++){
     int h=(2*j-15)*P/2+levels[f];
     val+=gap(A.cut(k,h),rev(B.cut(1-k,-h)),pool);
  }
  return val;
}
int nodes,rejects,leaves[2][5],deep,best,open,limit;
bool rec(Cell s,int depth){
  nodes++;deep=max(deep,depth);
  I dx=move(s,0),dy=move(s,1);
  if(!clip(s,dx,dy)){rejects++;return true;}
  I rx={s.x.lo-dx.hi,s.x.hi-dx.lo},ry={s.y.lo+dy.lo,s.y.hi+dy.hi};
  Strip A(s.x,s.y,s.t,a),B(rev(ry),rev(rx),s.u,b);
  // Every closed leaf keeps only guaranteed occupied subsegments, never a sample.
  int goal=limit-(a.m*a.r+b.m*b.r);
  for(int f=0;f<5;f++)for(int k=0;k<2;k++){
     int val=price(A,B,k,f);
     if(val<=goal){leaves[k][f]++;best=max(best,val);return true;}
  }
  int j=0,size=0;I *ds[]={&s.x,&s.y,&s.t,&s.u,&s.d};int wt[]={1,1,a.m,b.m,1};
  for(int i=0;i<5;i++){int v=width(*ds[i])*wt[i];if(v>size)size=v,j=i;}
  if(depth>100||nodes>=5000000||width(*ds[j])<2){
    open++;
    cerr<<"miss "<<a.m<<","<<a.r<<","<<b.m<<","<<b.r<<" val ";for(auto q:ds)cerr<<q->lo<<":"<<q->hi<<" ";
    for(int f=0;f<5;f++)for(int k=0;k<2;k++)cerr<<price(A,B,k,f)+a.m*a.r+b.m*b.r<<" ";
    cerr<<endl;return false;
  }
  I u=*ds[j];int mid=(u.lo+u.hi)/2;
  *ds[j]={u.lo,mid};if(!rec(s,depth+1))return false;
  *ds[j]={mid,u.hi};return rec(s,depth+1);
}
int main(){
 int t,d;
 while(cin>>a.m>>a.r>>b.m>>b.r>>limit>>t>>d){
   assert(a.m>0&&a.m<=10&&a.r>0&&a.r<=6&&b.m>0&&b.m<=10&&b.r>0&&b.r<=6);
   assert(250000<=t&&t<=M&&0<=d&&d<=M*a.r);
   nodes=best=rejects=deep=open=0;memset(leaves,0,sizeof(leaves));
   rec({{-H-E,H+E},{-H-E,H+E},{t,M},{t,M},{0,d}},0);
   cout<<a.m<<" "<<a.r<<" "<<b.m<<" "<<b.r<<" "<<limit<<" "<<t<<" "<<d<<" "<<nodes<<" "<<rejects<<" "<<deep<<" "<<best+a.m*a.r+b.m*b.r<<" "<<open;
   for(auto&v:leaves)for(auto i:v)cout<<" "<<i;
   cout<<endl;
 }
}
