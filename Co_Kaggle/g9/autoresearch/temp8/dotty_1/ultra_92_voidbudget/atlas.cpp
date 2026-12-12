#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <set>
#include <vector>
using ll=long long;
using u128=__uint128_t;
using i128=__int128_t;
constexpr ll U=1000000, Q=1000000;
const ll UNIT=1000000, DON=999995, ERR=17;
ll absll(ll x){return x<0?-x:x;}
i128 abs128(i128 x){return x<0?-x:x;}
struct V{ll a,b,d;};
V norm(ll p){return {Q*Q-p*p,2*Q*p,Q*Q+p*p};}
struct Don{ll x,y,t; V v;};
struct Plane{ll a,b; i128 gap;};
// Normalize each inner-square SAT row by U times both rational normal denominators.
std::array<Plane,4> planes(V d,V e,ll entrant){
 auto k=abs128(i128(d.a)*e.a+i128(d.b)*e.b)+abs128(i128(d.a)*e.b-i128(d.b)*e.a);
 i128 unit=i128(d.d)*e.d;
 return {{{d.a,d.b,(DON*unit+entrant*k)}, {-d.b,d.a,(DON*unit+entrant*k)},
          {e.a,e.b,(entrant*unit+DON*k)}, {-e.b,e.a,(entrant*unit+DON*k)}}};
}
bool hit(const std::array<Plane,4>& z,V d,V e,ll dx,ll dy,ll h){
 for(int i=0;i<4;i++){auto a=z[i].a,b=z[i].b;ll den=i<2?e.d:d.d;
  if(2*(abs128(i128(a)*dx+i128(b)*dy)+i128(h)*(absll(a)+absll(b)))*den>=z[i].gap)return false;
 }
 return true;
}
bool inside(Don p,ll dx,ll dy,ll h){
 auto a=p.v.a,b=p.v.b,d=p.v.d;
 i128 hproj=i128(h)*(absll(a)+absll(b));
 return 2*(abs128(i128(a)*dx+i128(b)*dy)+hproj)<i128(DON)*d
     && 2*(abs128(i128(-b)*dx+i128(a)*dy)+hproj)<i128(DON)*d;
}
int main(){
 int n,m,K,G,N,detail;ll step,origin,wallLo,wallHi;
 std::cin>>n>>m>>K>>G>>N>>detail>>step>>origin>>wallLo>>wallHi;
 const ll h=step/2;
 std::vector<Don>P(n);
 for(auto&p:P){std::cin>>p.x>>p.y>>p.t;p.v=norm(p.t);}
 struct Arc{ll t,s;V e;std::vector<std::array<Plane,4>> p;};
 std::vector<Arc>A(m);
 for (auto& a:A){std::cin>>a.t>>a.s;a.e=norm(a.t);for(auto p:P)a.p.push_back(planes(p.v,a.e,a.s));}
 std::vector<u128> selections;
 if(detail==2){int r;std::cin>>r;for(int z=0;z<r;z++){uint64_t hi,lo;std::cin>>hi>>lo;selections.push_back((u128(hi)<<64)|lo);}}
 std::vector<int>near;
 ll total=0, bcount=0, vcount=0, detailed=0;
 for(int y=0;y<G;y++)for(int x=0;x<G;x++){
  ll dx=origin+x*step+h,dy=origin+y*step+h;
  if(dx+h<=wallLo||dy+h<=wallLo||dx-h>=wallHi||dy-h>=wallHi)continue;
  near.clear();
  bool gap=true;
  for(int j=0;j<n;j++){
   if(absll(dx-P[j].x)>1500000||absll(dy-P[j].y)>1500000)continue;
   near.push_back(j); if(inside(P[j],dx-P[j].x,dy-P[j].y,h))gap=false;
  }
  if(gap&&detail!=2){std::cout<<"g "<<x<<" "<<y<<"\n";vcount++;}
  // Bounding wall minimum is the shared square's support. Integer scale U.
  const ll wsep=std::min({(dx+h)-wallLo,wallHi-(dx-h),(dy+h)-wallLo,wallHi-(dy-h)});
  if(wsep<490000)continue;
  std::set<u128>masks;std::vector<std::pair<int,u128>> bearing;
  for(int b=0;b<m;b++){auto&a=A[b];
   if(2*i128(wsep)*a.e.d<i128(a.s)*(absll(a.e.a)+absll(a.e.b)))continue;
   u128 mask=0;int t=0;
   for(int j:near)if(hit(a.p[j],P[j].v,a.e,dx-P[j].x,dy-P[j].y,h)){
     mask|=(u128(1)<<j);t++;if(t>K)break;
   }
   if(t>K)continue;
   if(detail==2){for(size_t g=0;g<selections.size();g++)if((mask&selections[g])==mask){
      std::cout<<"f "<<g<<" "<<x<<" "<<y<<" "<<b<<"\n";detailed++;
     }continue;}
   if(detail==1)bearing.emplace_back(b,mask);
   masks.insert(mask);
  }
  // An option with a smaller barrier mask dominates the same spatial cell.
  std::vector<u128>dom;
  for(auto a:masks){bool d=false;for(auto b:dom)if((a&b)==b){d=true;break;}
    if(!d)dom.push_back(a);}
  for(auto mask:dom){
    std::cout<<"p "<<x<<" "<<y<<" "<<(uint64_t)(mask>>64)<<" "<<(uint64_t)mask<<"\n";total++;
  }
  for(auto [b,mask]:bearing){
    std::cout<<"b "<<x<<" "<<y<<" "<<b<<" "<<(uint64_t)(mask>>64)<<" "<<(uint64_t)mask<<"\n";detailed++;
  }
  bcount+=!dom.empty();
 }
 std::cerr<<"records "<<total<<" centers "<<bcount<<" gap "<<vcount<<" angle options "<<detailed<<"\n";
}
