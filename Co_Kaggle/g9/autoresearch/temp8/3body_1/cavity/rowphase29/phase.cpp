#include <cmath>
#include <algorithm>
#include <utility>
#include <vector>
#include <array>
const int N=9,M=11,T=20,K=7;using Pair=std::pair<double,int>;
extern "C" void phases(const double*bank,double angle,double vp,double*out,double*sum,int*capacity){
 const double c=cos(angle),s=sin(angle),h=.5*(fabs(c)+fabs(s)),H=.5+h,L=5.94044;
 double cost[N][M][T],sorted[N][K+1][T]={},xx[N][M][T],yy[N][M][T];int order[N][T][M];
 capacity[0]=capacity[1]=0;int counts[N][T]={};
 std::vector<std::pair<int,int>> labels[2];double bestL=1e10;
 for(int t=0;t<T;t++){std::vector<Pair> all;int locked=0;
  for(int r=0;r<N;r++){
   std::array<Pair,M> local;double v=r-4+vp;
   for(int j=0;j<M;j++){
    double u=j-5+(t+.5)/T-.5;double x=c*u-s*v,y=s*u+c*v;xx[r][j][t]=x;yy[r][j][t]=y;
    double w=std::max(0.,fabs(x)+h-L/2),z=std::max(0.,fabs(y)+h-L/2),e=1.5*(w*w+z*z);
    for(int k=0;k<15;k++){double a=x-bank[2*k],b=y-bank[2*k+1];if(fabs(a)>=H||fabs(b)>=H)continue;double pen=H-std::max(std::max(fabs(a),fabs(b)),std::max(fabs(a*c+b*s),fabs(-a*s+b*c)));if(pen>0)e+=pen*pen;}
    cost[r][j][t]=e;local[j]={e,j};all.push_back({e,r*M+j});counts[r][t]+=(e<1.e-20);
   }
   std::sort(local.begin(),local.end());for(int j=0;j<M;j++){order[r][t][j]=local[j].second;if(j<K)sorted[r][j+1][t]=sorted[r][j][t]+local[j].first;}
   locked+=counts[r][t];
  }
  capacity[0]=std::max(locked,capacity[0]);std::sort(all.begin(),all.end());double z=0;for(int k=0;k<14;k++)z+=all[k].first;
  if(z<bestL){bestL=z;labels[0].clear();for(int k=0;k<14;k++)labels[0].push_back({all[k].second/M,all[k].second%M});}
 }
 double dp[N+1][15];int back[N+1][15]={},ph[N][K+1]={};for(auto& row:dp)std::fill(row,row+15,1e10);dp[0][0]=0;
 for(int r=0;r<N;r++){capacity[1]+=*std::max_element(counts[r],counts[r]+T);
  for(int k=0;k<=K;k++){int t=std::min_element(sorted[r][k],sorted[r][k]+T)-sorted[r][k];ph[r][k]=t;
   for(int used=0;used+k<=14;used++){double z=dp[r][used]+sorted[r][k][t];if(z<dp[r+1][used+k]){dp[r+1][used+k]=z;back[r+1][used+k]=k;}}}}
 for(int r=N-1,used=14;r>=0;r--){int k=back[r+1][used],t=ph[r][k];used-=k;for(int j=0;j<k;j++)labels[1].push_back({r,order[r][t][j]});}
 for(int source=0;source<2;source++){ // Both arms now use SAME 14 integer sites.
  double e[N][T]={};for(auto v:labels[source])for(int t=0;t<T;t++)e[v.first][t]+=cost[v.first][v.second][t];
  double joint[T]={};for(auto& row:e)for(int t=0;t<T;t++)joint[t]+=row[t];int lt=std::min_element(joint,joint+T)-joint;
  for(int mode=0;mode<2;mode++){int ci=source*2+mode,k=0;sum[ci]=0;
   for(auto ij:labels[source]){int r=ij.first,j=ij.second,t=mode?std::min_element(e[r],e[r]+T)-e[r]:lt;
    out[(ci*14+k)*4]=xx[r][j][t];out[(ci*14+k)*4+1]=yy[r][j][t];out[(ci*14+k)*4+2]=r;out[(ci*14+k)*4+3]=j;sum[ci]+=cost[r][j][t];k++;}}}
}
