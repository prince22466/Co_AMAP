#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <array>
#include <numeric>
#include <iostream>
using namespace std;
using ll=long long;
constexpr int L=139, NN=L*L, D=1064;
constexpr ll T=843598253LL,N=1000000000LL;
int id(int x,int y){return (69+x)*139+69+y;}
ll W[NN],w[D],d[D],capacity[5],over[5],rows[5],chargeMin[5];
int pairtype[D][D],flag[D],last[D],lst[D],pos[D],common[D][D];
ll cost[D],len[D];
constexpr int K=17;
int nk;ll patch[K][NN],slack[K],pass[K][4],mins[K][4];
vector<int> owned[D];
vector<int> block[NN];
vector<pair<int,ll>> debit[NN];
int stamps=0;
ll A[4][5],loss[4][5],maxbad[4][5];
void scan(vector<int>& z,int t){
  int stamp=++stamps;
  ll s=0;int n=0;
  for(int p:z){
    s+=W[p];
    for(int q:block[p])flag[q]=stamp;
  }
  ++rows[t];
  chargeMin[t]=min(chargeMin[t],s);
  // Independent closures use the original (unaugmented) reduced masks.
  for(int j=0;j<nk;j++){
     ll v=0;
     for(int p:z)v+=patch[j][p];
     if(v<0)continue; // a paid mask intersects it
     pass[j][t]++;mins[j][t]=min(mins[j][t],v);
     assert(v>=(t==3?0:t==0?796215191LL:N));
  }
  if(t==0&&s<T){ // free unit covered by its own carrier
    for(int p:z)for(int q:block[p])++cost[q];
    bool exact=false;
    for(int p:z)for(int q:block[p]){if(cost[q]==(int)z.size()&&cost[q]==len[q])exact=true;cost[q]=0;}
    bool corner=false;
    for(int a:{-1,1})for(int b:{-1,1}){
       bool x=false,y=false;
       for(int p:z){x|=(p/139-69)*a>=65;y|=(p%139-69)*b>=65;}
       if(x&&y&&s+W[id(60*a,60*b)]>=T&&find(z.begin(),z.end(),id(60*a,60*b))==z.end())corner=true;
    }
    assert(exact!=corner);
    ++capacity[corner?1:0];
    if(corner){
      int a=z[0]/139<69?-1:1,b=z[0]%139<69?-1:1;
      int p=id(60*a,60*b);
      assert(find(z.begin(),z.end(),p)==z.end());
      z.push_back(p);s+=W[p];
      for(int q:block[p])flag[q]=stamp;
      assert(s>=T);
    }
  }
  ll cap=t==0?max(0LL,s-T):t==3?s:s-N;
  assert(cap>=0);
  for(int p:z)for(auto [q,v]:debit[p])if(flag[q]!=stamp){
    if(last[q]!=stamp){d[q]=0;last[q]=stamp;lst[n++]=q;}
    d[q]+=v;
  }
  int m=0;
  for(int i=0;i<n;++i)if(d[lst[i]]>0){
    int q=lst[i];pos[m++]=q;assert(d[q]<=cap);
  }
  int qmax=(t==0?3:4);
  int used[4];
  auto walk=[&](auto&&self,int start,int depth,ll val)->void{
     for(int i=start;i<m;++i){
       int a=pos[i],j=0;while(j<depth&&!common[a][used[j]])j++;
       if(j<depth)continue;
       used[depth]=a;ll next=val+d[a];int k=depth+1;
       A[t][k]++;
       if(next>cap){
          loss[t][k]++;
          std::cerr<<t<<" "<<k;for(int u=0;u<k;u++)std::cerr<<" "<<used[u];std::cerr<<"\n";maxbad[t][k]=max(maxbad[t][k],next-cap);
          for(int l=0;l<depth;l++)for(int p=l+1;p<k;p++){
             int x=used[l],y=used[p];pairtype[x][y]|=1<<(4*t+k);pairtype[y][x]=pairtype[x][y];
          }
       }else if(k<qmax)self(self,i+1,k,next);
     }
  };
  walk(walk,0,0,0);
}
int main(){
 ios::sync_with_stdio(false);cin.tie(nullptr);
 fill(chargeMin,chargeMin+5,1LL<<60);
 for(auto &x:W)cin>>x;
 assert(accumulate(W,W+NN,0LL)==189374393009LL);
 for(int i=0;i<D;i++){
   int m,n;cin>>m>>n;len[i]=m;
   for(int j=0;j<m;j++){int k;cin>>k;block[k].push_back(i);w[i]+=W[k];owned[i].push_back(k);}
   ll add=0;
   for(int j=0;j<n;j++){int k;ll x;cin>>k>>x;assert(find(owned[i].begin(),owned[i].end(),k)==owned[i].end());assert(abs(x)<2*N);debit[k].push_back({i,x});add+=x;}
   assert(add+w[i]>=T);
 }
 for(int p=0;p<NN;p++)for(int a:block[p])for(int b:block[p])common[a][b]=1;
 cin>>nk;assert(nk==0||nk==K);
 for(int j=0;j<nk;j++){
   int m,n;cin>>m>>n;
   auto r=patch[j];copy(W,W+NN,r);fill(mins[j],mins[j]+4,1LL<<60);
   for(int k=0;k<m;k++){
     int i;cin>>i;assert(0<=i&&i<D);
     for(auto p:owned[i]){assert(r[p]>=0);r[p]=-1000000000000LL;}
   }
   for(int i=0;i<n;i++){
     int z;ll x;cin>>z>>x;assert(r[z]>=0&&abs(x)<2*N);r[z]-=x;assert(r[z]>=0&&r[z]<4*N);
   }
   ll cash=0;for(int p=0;p<NN;p++)cash+=max(0LL,r[p]);
   slack[j]=186*N+(4-m)*796215191LL-cash;assert(slack[j]>0);
 }
 for(int t=0;t<2;t++){
   int n;cin>>n;
   while(n--){
     int m,guard;cin>>m>>guard;
     vector<pair<int,int>> Q(m);vector<int>Z(m);
     int xlo=69,xhi=-69,ylo=69,yhi=-69,xs=0,ys=0;
     for(auto &[x,y]:Q){cin>>x>>y;xlo=min(xlo,x);xhi=max(xhi,x);ylo=min(ylo,y);yhi=max(yhi,y);xs+=x;ys+=y;}
     for(int a=-69-xlo;a<=69-xhi;a++)for(int b=-69-ylo;b<=69-yhi;b++){
       if((a+b)%2||max(abs(a*m+xs),abs(b*m+ys))>guard)continue;
       for(int i=0;i<m;i++)Z[i]=id(a+Q[i].first,b+Q[i].second);
       scan(Z,t);Z.resize(m);
     }
   }
 }
 for(int i=0;i<8;i++){
   vector<int> z(45);
   for(auto &k:z)cin>>k;
   scan(z,2);
 }
 for(int i=0;i<NN;i++)if(i%2==0){vector<int> s{i};scan(s,3);}
 assert(cin);
 for(int t=0;t<4;t++)cout<<t<<" "<<rows[t]<<" "<<chargeMin[t]<<" "<<capacity[t]<<"\n";
 for(int t=0;t<4;t++)for(int k=1;k<=4;k++)cout<<A[t][k]<<' '<<loss[t][k]<<' '<<maxbad[t][k]<<'\n';
 for(int i=0;i<nk;i++){
   cout<<slack[i];for(int t=0;t<4;t++)cout<<" "<<pass[i][t]<<" "<<mins[i][t];cout<<"\n";
 }
 for(int i=0;i<D;i++)for(int j=0;j<i;j++)if(pairtype[i][j])cout<<j<<" "<<i<<" "<<pairtype[i][j]<<"\n";
}
