// Pair test for the full old slot universe. No symmetry on occupants.
#include <bits/stdc++.h>
using namespace std;
using ll=long long;
constexpr int N=96, G=6, K=288, V=2788, L=1904;
constexpr int M=10000000,Z=9998000,R=6980000,W=176930430,A=(W-M)/2;
constexpr ll cost=4000000LL, budget=4000000904LL;
struct B {int x,X,y,Y;};
struct Cell {B b; long long total=0;vector<int> cl;unsigned char miss[120]={},hits[G]={};int freed=0,all_core=0;};
B d[V];int kind[V];
int high(int x,int X,int p,int P){return max(abs(x-P),abs(p-X));}
ll sq(int a){return ll(a)*a;}
bool clash(B q,int i){
    auto h=d[i];
    if(i<K){
        int x=h.x+h.y,y=h.x-h.y;
        int a=max(0,high(q.x+q.y,q.X+q.Y,x,x)-R);
        int b=max(0,high(q.x-q.Y,q.X-q.y,y,y)-R);
        return sq(a)+sq(b)<sq(M)/2;
    }
    int a=max(0,high(q.x,q.X,h.x,h.X)-Z/2),b=max(0,high(q.y,q.Y,h.y,h.Y)-Z/2);
    return sq(a)+sq(b)<sq(M)/4;
}
int main(){
 vector<int> blocks[L];ll w[L];int mk[G][289][2],h[G];
 for(int i=0;i<V;i++)cin>>d[i].x>>d[i].X>>d[i].y>>d[i].Y>>kind[i];
 for(int i=0;i<L;i++){int n;cin>>w[i]>>n;blocks[i].resize(n);for(int&v:blocks[i])cin>>v;}
 for(int j=0;j<G;j++){cin>>h[j];for(auto&p:mk[j])cin>>p[0]>>p[1];}
 assert(cin);
 vector<Cell> stages;int m=0;
 int pressure[50]={};
 auto grid=[](int j){return int(-A+2LL*A*j/N);};
 for(int x=0;x<N;x++)for(int y=0;y<N;y++){
    Cell c;c.b={grid(x),grid(x+1),grid(y),grid(y+1)};B b=c.b;
    bool bad[V];int r=0;
    for(int i=0;i<V;i++){bad[i]=clash(b,i);
        if(i<K&&kind[i]<=1000)c.all_core+=bad[i];
        if(i<K&&kind[i]==999){c.miss[r++]=bad[i];c.freed+=bad[i];}
    }
    assert(r==116);
    for(int i=0;i<L;i++){
        bool all=true;for(int u:blocks[i])if(!bad[u]){all=false;break;}
        if(all){c.cl.push_back(i);c.total+=w[i];}
    }
    for(int j=0;j<G;j++)for(auto [u,v]:mk[j])
        c.hits[j]+=(sq(high(b.x,b.X,u,u))+sq(high(b.y,b.Y,v,v))<sq(M)/4);
    pressure[min(49,int(c.total/(100000000LL)))]++;
    stages.push_back(c);m++;
 }
 ll collision=0,dual=0,core=0,forced=0,deficit=0,strict=0,still=0,shared=0;
 int stamp[L]={};
 for(int i=0;i<m;i++){
    auto&p=stages[i];B a=p.b;
    for(int u:p.cl)stamp[u]=i+1;
    for(int j=0;j<i;j++){
        auto&q=stages[j];B b=q.b;
        if(sq(high(a.x,a.X,b.x,b.X))+sq(high(a.y,a.Y,b.y,b.Y))<sq(M)){collision++;continue;}
        ll sum=p.total+q.total;bool single=sum>budget;
        for(int u:q.cl)if(stamp[u]==i+1)sum-=w[u];
        if(single&&sum<=budget)shared++;
        if(sum>budget){dual++;continue;}
        int f=0,hits=0;
        for(int g=0;g<G;g++){
            int t=int(p.hits[g])+q.hits[g];
            f=max(f,t-1-h[g]);hits=max(hits,t);
        }
        if(hits>=2)core++;
        if(sum+cost*f>budget){deficit++;continue;}
        if(sum+cost*max(f,p.freed+q.freed)>budget){
            int k=p.freed+q.freed;
            for(int t=0;t<116;t++)k-=p.miss[t]*q.miss[t];
            if(sum+cost*max(k,f)>budget){forced++;continue;}
        }
        if(!p.all_core&&!q.all_core&&hits<=1)strict++;
        still++;
    }
 }
 cout<<m<<" "<<collision<<" "<<dual<<" "<<core<<" "<<deficit<<" "<<forced<<" "<<strict<<" "<<still<<" "<<shared<<"\n";
 for(auto x:pressure)cout<<x<<" ";cout<<"\n";
}
