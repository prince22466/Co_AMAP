// A bounded maximum-clique search on the SAT compatibility graph.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <chrono>
#include <array>
using Bits=std::array<uint64_t,24>;
static bool nonempty(const Bits&x){for(auto t:x)if(t)return true;return false;}
static void drop(Bits&x,int j){x[j/64]&=~(1ULL<<(j%64));}
static int first(const Bits&x){for(int i=0;i<24;i++)if(x[i])return 64*i+__builtin_ctzll(x[i]);return -1;}
static Bits cap(const Bits& x,const Bits& y){Bits out;for(int j=0;j<24;j++)out[j]=x[j]&y[j];return out;}
struct Search{
 std::vector<Bits> g;std::vector<int> best, stack;int target;long nodes=0,limit;bool timed=false,done=false;
 Search(int n,int t,long m):g(n),target(t),limit(m){}
 void explore(Bits p){
  if(done)return;
  if(++nodes>limit){timed=done=true;return;}
  std::vector<int> order,colors;
  Bits work=p;int bound=0;
  // Greedy proper coloring upper-bounds possible independent-set additions.
  while(nonempty(work)){
   Bits q=work;++bound;
   while(nonempty(q)){
     int j=first(q);
     order.push_back(j);colors.push_back(bound);drop(work,j);drop(q,j);
     for(int k=0;k<24;k++)q[k]&=~g[j][k];
   }
  }
  for(int i=int(order.size())-1;i>=0;i--){
   if(colors[i]+int(stack.size())<=int(best.size()))return;
   int j=order[i];stack.push_back(j);
   if(stack.size()>best.size()){best=stack;if(int(best.size())>=target){done=true;return;}}
   Bits q=cap(p,g[j]);
   if(nonempty(q))explore(q);
   if(done)return;
   stack.pop_back();drop(p,j);
  }
 }
};
extern "C" int solve(int n,int target,int pairs,const int*i,const int*j,int lim,int*out,int*info){
 if(n>1536)return -1;
 Search s(n,target,lim);
 Bits p={};for(int x=0;x<n;x++)p[x/64]|=1ULL<<(x%64);
 for(int x=0;x<n;x++){s.g[x]=p;drop(s.g[x],x);}
 for(int k=0;k<pairs;k++){drop(s.g[i[k]],j[k]);drop(s.g[j[k]],i[k]);}
 s.explore(p);
 info[0]=s.timed;info[1]=int(s.nodes);
 for(size_t a=0;a<s.best.size();a++)out[a]=s.best[a];
 return s.best.size();
}
