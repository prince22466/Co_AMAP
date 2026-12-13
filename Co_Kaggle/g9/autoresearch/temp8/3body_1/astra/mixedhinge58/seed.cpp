#include <bits/stdc++.h>
using namespace std; using U=uint64_t;
struct Pl {int type,cx,cy,rot,fl; U bits;};
vector<Pl>by[64],pick,best; unsigned long long nodes=0; U holes,answer=0;
bool dfs(U occupied,int s,int l,int d,int left,int rows,int cols){
 ++nodes;if(~occupied==0){if(s||l||d||left||__builtin_popcount(rows)!=6||__builtin_popcount(cols)!=6)return false;answer=holes;best=pick;return true;}
 int b=__builtin_ctzll(~occupied);
 for(auto &pl:by[b]){
  if((pl.type==0&&!s)||(pl.type==1&&!l)||(pl.type==2&&!d)||(occupied&pl.bits))continue;
  pick.push_back(pl);
  if(dfs(occupied|pl.bits,s-(pl.type==0),l-(pl.type==1),d-(pl.type==2),left,rows,cols))return true;
  pick.pop_back();
 }
 if(left && !(rows&(1<<(b/8)))&&!(cols&(1<<(b%8)))){
  U cell=1ULL<<b;holes|=cell;
  if(dfs(occupied|cell,s,l,d,left-1,rows|(1<<(b/8)),cols|(1<<(b%8))))return true;
  holes^=cell;
 }
 return false;
}
int main(int argc,char**argv){
 set<U>dedup;int XY[3][4][2]={{{-3,-1},{-1,-1},{-1,1},{1,1}},{{-3,-1},{-1,-1},{-1,1},{-1,3}},{{-3,-1},{-1,-1},{0,0},{0,0}}};
 for(int type:{0,1,2})for(int fl:{1,-1})for(int t=0;t<4;t++)for(int x=0;x<=8;x++)for(int y=0;y<=8;y++){
  U mask=0;bool ok=true;
  for(int j=0;j<(type==2?2:4);j++){int a=XY[type][j][0],b=XY[type][j][1]*fl;for(int z=0;z<t;z++){int c=a;a=-b;b=c;}
   int i=(2*x+a-1)/2,h=(2*y+b-1)/2;if(i<0||i>7||h<0||h>7){ok=false;break;}mask|=1ULL<<(8*h+i);}
  if(ok&&dedup.insert(mask).second)by[__builtin_ctzll(mask)].push_back({type,x,y,t,fl,mask});
 }
 int key=argc>1?atoi(argv[1]):37;mt19937 engine(key);for(auto& x:by)shuffle(x.begin(),x.end(),engine);
 bool ok=dfs(0,7,7,1,6,0,0);
 cout<<"{\n\"legal_placements\":"<<dedup.size()<<",\"nodes\":"<<nodes<<",\"holes_bitmap\":\""<<hex<<answer<<dec<<"\",\n\"pieces\":[";
 if(ok){int ix=0;for(auto&p:best)cout<<(ix++?",":"")<<"["<<p.type<<","<<p.cx<<","<<p.cy<<","<<p.rot<<","<<p.fl<<"]";}
 cout<<"]}\n";return !ok;
}
