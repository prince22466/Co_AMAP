#include <bits/stdc++.h>
using namespace std; using U=uint64_t;
struct Pl {int k,cx,cy,rot,fl; U bits;};
vector<Pl>by[64],pick,best; unsigned long long nodes[13]{},leaves[13]{};int goal; U holes,answer=0;
bool dfs(U occupied,int k,int dom,int holesleft,int rows,int cols){
 ++nodes[goal];
 if(__builtin_popcount(rows)+__builtin_popcount(cols)+2*holesleft<goal)return false;
 if(~occupied==0){++leaves[goal]; if(k||dom||holesleft)return false;answer=holes;best=pick;return true;}
 int b=__builtin_ctzll(~occupied);
 for(auto &pl:by[b]){
  if((pl.k==4&&!k)||(pl.k==2&&!dom)||(occupied&pl.bits))continue;
  pick.push_back(pl);
  if(dfs(occupied|pl.bits,k-(pl.k==4),dom-(pl.k==2),holesleft,rows,cols))return true;
  pick.pop_back();
 }
 if(holesleft){
  U cell=1ULL<<b;holes|=cell;
  if(dfs(occupied|cell,k,dom,holesleft-1,rows|(1<<(b/8)),cols|(1<<(b%8))))return true;
  holes^=cell;
 }
 return false;
}
int main(){
 set<U>dedup;
 int XY[4][2]={{-3,-1},{-1,-1},{-1,1},{1,1}};
 for(int n:{4,2})for(int fl:{1,-1})for(int t=0;t<4;t++)for(int x=0;x<=8;x++)for(int y=0;y<=8;y++){
  U mask=0;bool ok=true;
  for(int j=0;j<n;j++){int a=XY[j][0],b=XY[j][1]*fl;for(int z=0;z<t;z++){int c=a;a=-b;b=c;}
   int i=(2*x+a-1)/2,h=(2*y+b-1)/2;if(i<0||i>7||h<0||h>7){ok=false;break;}mask|=1ULL<<(8*h+i);}
  if(ok&&dedup.insert(mask).second)by[__builtin_ctzll(mask)].push_back({n,x,y,t,fl,mask});
 }
 cerr<<"legal placements "<<dedup.size()<<"\n";
 for(goal=12;goal>=0;goal--){holes=0;pick.clear();bool ok=dfs(0,14,1,6,0,0);
  cout<<goal<<" "<<boolalpha<<ok<<" nodes "<<nodes[goal]<<" leaves "<<leaves[goal]<<endl;
  if(ok){cout<<"holes "<<hex<<answer<<dec<<"\n";for(auto&p:best)cout<<p.k<<" "<<p.cx<<" "<<p.cy<<" "<<p.rot<<" "<<p.fl<<"\n";break;}
 }
}
