#include <algorithm>
#include <array>
#include <iostream>
#include <vector>
using namespace std;
using L=long long;
int main(){
 vector<array<int,5>> P;array<int,5> t={0,1,2,3,4};
 do{P.push_back(t);}while(next_permutation(t.begin(),t.end()));
 vector<array<int,5>> rank(P.size());
 for(int i=0;i<120;i++)for(int j=0;j<5;j++)rank[i][P[i][j]]=j;
 int N;cin>>N;
 for(int k=0;k<N;k++){
  array<L,5> ax,ay;
  for(int j=0;j<5;j++)cin>>ax[j]>>ay[j];
  L best=(1LL<<60), anyw=best;long long tested=0;
  array<L,5> X,Y;int B=-1;
  for(int m=0;m<32;m++){
   array<L,5> w=ax,h=ay;
   for(int j=0;j<5;j++)if((m>>j)&1)swap(w[j],h[j]);
   for(const auto&A:P)for(const auto&R:rank){
    array<L,5> x={},y={};
    L sx=0,sy=0;
    for(int q=0;q<5;q++){
     int i=A[q];
     for(int s=0;s<q;s++){
      int j=A[s];
      if(R[j]<R[i])x[i]=max(x[i],x[j]+w[j]);
      else y[i]=max(y[i],y[j]+h[j]);
     }
     sx=max(sx,x[i]+w[i]);sy=max(sy,y[i]+h[i]);
    }
    tested++;
    L S=max(sx,sy);anyw=min(anyw,S);
    if(S>=best)continue;
    bool cut=false;
    for(int a=0;a<2&&!cut;a++){
     const auto& X0=(a?y:x);const auto& W0=(a?h:w);
     for(int i=0;i<5&&!cut;i++){
      L line=X0[i]+W0[i];bool u=false,v=false,span=false;
      for(int j=0;j<5;j++){
       if(X0[j]+W0[j]<=line)u=true;
       else if(X0[j]>=line)v=true;
       else span=true;
      }
      if(u&&v&&!span)cut=true;
     }
    }
    if(!cut){best=S;X=x;Y=y;B=m;}
   }
  }
  cout<<anyw<<" "<<best<<" "<<tested<<" "<<B;
  for(int j=0;j<5;j++)cout<<" "<<(B>=0?X[j]:0)<<" "<<(B>=0?Y[j]:0);
  cout<<"\n";
 }
}
