#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>
using ll=long long;
using u64=uint64_t;
using i128=__int128_t;
constexpr ll U=1000000, Q=1000000;
ll absll(ll x){return x<0?-x:x;}
i128 abs128(i128 x){return x<0?-x:x;}
struct V{ll a,b,d;};
V norm(ll p){return {Q*Q-p*p,2*Q*p,Q*Q+p*p};}
struct Plane{ll a,b,d; i128 gap;};
std::array<Plane,4> planes(V d,V e,ll sd,ll se){
 auto k=abs128(i128(d.a)*e.a+i128(d.b)*e.b)+abs128(i128(d.a)*e.b-i128(d.b)*e.a);
 i128 unit=i128(d.d)*e.d;
 return {{{d.a,d.b,e.d,(sd*unit+se*k)}, {-d.b,d.a,e.d,(sd*unit+se*k)},
          {e.a,e.b,d.d,(se*unit+sd*k)}, {-e.b,e.a,d.d,(se*unit+sd*k)}}};
}
bool compat(const std::array<Plane,4>& z,ll dx,ll dy,ll h){
 for(auto [a,b,d,gap]:z)
  if(2*(abs128(i128(a)*dx+i128(b)*dy)+i128(h)*(absll(a)+absll(b)))*d>=gap)return true;
 return false;
}
int main(){
 int m,n,mode;ll step;
 std::cin>>m>>n>>step>>mode;
 std::vector<std::pair<ll,ll>> A(m);
 for (auto& [t,s]:A)std::cin>>t>>s;
 std::vector<std::vector<std::array<Plane,4>>> T(m);
 for(int i=0;i<m;i++)for(auto [t,s]:A)
     T[i].push_back(planes(norm(A[i].first),norm(t),A[i].second,s));
 struct Cell{ll x,y;u64 a;};
 std::vector<Cell>P(n);
 for(auto& c:P)std::cin>>c.x>>c.y>>c.a;
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
    ll dx=(P[i].x-P[j].x)*step,dy=(P[i].y-P[j].y)*step;
    ll mx=absll(dx)+step,my=absll(dy)+step;
    if(mx*mx+my*my<U*U)continue;
    std::vector<std::pair<int,u64>>R;
    for(u64 x=P[i].a;x;x&=x-1){
        int a=__builtin_ctzll(x);u64 tmp=0;
        for(u64 y=P[j].a;y;y&=y-1){
            int b=__builtin_ctzll(y);
            if(compat(T[a][b],dx,dy,step)){tmp|=(1ULL<<b);if(!mode)break;}
        }
        if(tmp){R.push_back({a,tmp});if(!mode)break;}
    }
    if(!R.empty()){std::cout<<i<<" "<<j;if(mode)for(auto [a,b]:R)std::cout<<" "<<a<<" "<<b;std::cout<<"\n";}
 }
}
