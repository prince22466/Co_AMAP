#include "geometry.hpp"
using namespace sat;
int main(){
 int width=init();
 int bot,top;assert(scanf("%d%d",&bot,&top)==2);
 vector<Box> a;vector<int> row;
 for(int y=bot;y<top;y+=width)
 for(int x=M/2;x<W-M/2;x+=width){
  Box b{x,min(W-500000,x+width),y,min(top,y+width),~U(0)};
  if(prune(b)&&prune(b))a.push_back(b),row.push_back(y);
 }
 int Nf=a.size();
 vector<vector<char>> edge(Nf);
 struct Pred{int idx,dp,via;};
 vector<vector<Pred>> f(Nf);
 int best=0,slot=0;long long ns=0,tries=0;
 for(int j=0;j<Nf;j++){
    int i=j-1;edge[j].assign(j,0);
    for (;i>=0;i--){
      Box b=a[i],c=a[j];
      if(row[j]-row[i]>=1500000+width)break;
      if(paircut(b,c))edge[j][i]=1;
    }
    int mem=i,zi=-1;
    for(;i>=0;i--)if(zi<0||f[i][0].dp>=f[zi][0].dp)zi=i;
    if(zi>=0) f[j].push_back({zi,f[zi][0].dp+1,0});
    f[j].push_back({-1,1,-1});
    for(i=mem+1;i<j;i++)if(edge[j][i]){
       for(int u=0;u<(int)f[i].size();u++){
           tries++;auto p=f[i][u];
           if(p.idx<=mem||edge[j][p.idx]){
              ns++;f[j].push_back({i,p.dp+1,u});break;
           }
       }
    }
    edge[j].clear();edge[j].shrink_to_fit();
    sort(f[j].begin(),f[j].end(),[](Pred p,Pred q){if(p.dp!=q.dp)return p.dp>q.dp;return p.idx<q.idx;});
    if(f[j][0].dp>best)best=f[j][0].dp,slot=j;
 }
 printf("cells %d states %lld tries %lld cap %d\n",Nf,ns,tries,best);
}

