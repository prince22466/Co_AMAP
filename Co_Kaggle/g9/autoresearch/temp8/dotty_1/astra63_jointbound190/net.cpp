#include <algorithm>
#include <vector>
#include <utility>
#include <cstdint>
#include <cmath>
#include <cassert>
using namespace std;
using ll=int64_t;
struct price {
  int q;
  ll val;
};
constexpr ll block=1000000000000LL;
constexpr ll future=100000000LL;
constexpr int L=139*139;
extern "C" void restore(const int nz,const ll* pts,const int k,const short*V,ll*W,const int h,const int*H,ll*cost){
  int nc=0;
  static vector<price> mark[L+1];
  for(int p=0;p<=L;p++)mark[p].clear();
  for(int i=0;i<nz;++i,pts+=3){
    int q=pts[0],p=pts[1];
    mark[p].push_back({q,pts[2]});
    nc=max(nc,q+1);
  }
  if(!nc)return;
  vector<char> cross(nc*nc);
  for(auto &a:mark)for(auto x:a)if(x.val==-block)for(auto y:a)if(y.val==-block)cross[x.q*nc+y.q]=1;
  vector<ll> value(nc);vector<int> active(nc),good(nc),stamp(nc,-1);
  for(int i=0;i<k+h;++i){
    ll& w=i<k?W[i]:cost[i-k];
    if(!w)continue;
    int m=0;
    for(int j=0;j<(i<k?50:1);j++){
      int p=i<k?V[i*50+j]:H[i-k];
      for(auto x:mark[p]){
        if(stamp[x.q]!=i){stamp[x.q]=i;active[m++]=x.q;value[x.q]=0;}
        value[x.q]+=x.val;
      }
    }
    int z=0,mult=1;ll high=0;
    for(int j=0;j<m;j++)if(value[active[j]]>0){
      int a=active[j];
      if(value[a]>=future/10*7&&false)continue;
      if(value[a]>=10000000000LL){++mult;continue;}
      good[z++]=a;high=max(high,value[a]);
    }
    for(int j=0;j<z;j++)for(int l=0;l<j;l++){
      int a=good[j],b=good[l];
      if(cross[a*nc+b])continue;
      high=max(high,value[a]+value[b]);
      for(int q=0;q<l;q++){
        int c=good[q];
        if(!cross[a*nc+c]&&!cross[b*nc+c])high=max(high,value[a]+value[b]+value[c]);
      }
    }
    w=max(ll(0),w-high)/mult;
  }
}
