#include <algorithm>
#include <cassert>
#include <ctime>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <sys/resource.h>
using namespace std;
constexpr int S=1600, N=324, CAP=32460;
struct F { int a=0,b=0; }; // (a+b sqrt2)/S
F num(int k){return {k*S,0};}
F operator+(F a,F b){return {a.a+b.a,a.b+b.b};}
F operator-(F a,F b){return {a.a-b.a,a.b-b.b};}
F hf(F t){assert(t.a%2==0&&t.b%2==0);return {t.a/2,t.b/2};}
F dmul(F t){assert(t.a%2==0);return {t.b,t.a/2};}
int sg(F t){if(t.a==0)return (t.b>0)-(t.b<0);if(t.b==0 || (t.a>0)==(t.b>0))return t.a>0?1:-1; long long k=1LL*t.a*t.a-2LL*t.b*t.b;assert(k!=0);return (t.a>0)==(k>0)?1:-1;}
bool operator<(F l,F r){return sg(l-r)<0;}
bool operator==(F l,F r){return l.a==r.a&&l.b==r.b;}
F mag(F t){return sg(t)<0?F{}-t:t;}
int floorF(F t){int k=(t.a+t.b)/S;while(t<num(k))--k;while(!(t<num(k+1)))++k;return k;}
F mod(F t){return t-num(floorF(t));}
const F Z{},H{800,0},I{1600,0},d{0,800},g=H+d,W{29592,0},Wplus{24000,4000};
using Phase=pair<F,F>;
struct P{F x,y,q,v; int i,j;};
using Vec=vector<P>;
int bit(int i,int j,int arm){return arm?i>=9:(i>=14||(i>=4&&i+j>=17));}
Vec makeU(F side,int arm){Vec U; F h=side-num(18);for(int i=0;i<18;i++)for(int j=0;j<18;j++){
 F x=num(i)+H+(bit(i,j,arm)?h:Z),y=num(j)+H+(bit(j,i,arm)?h:Z);
 assert(!(x<H||y<H||side<x+H||side<y+H));for(auto p:U)assert(!(mag(x-p.x)<I&&mag(y-p.y)<I));
 U.push_back({x,y,dmul(x+y-side),dmul(y-x),i,j});}return U;}
bool cross(const P&a,const P&b){return mag(a.x-b.x)<g&&mag(a.y-b.y)<g&&mag(a.q-b.q)<g&&mag(a.v-b.v)<g;}
Vec makeD(F side,F u,F w){Vec D;D.reserve(384);F m=hf(side),b=dmul(side);for(int i=-13;i<=12;i++)for(int j=-13;j<=12;j++){
 F q=num(i)+u,v=num(j)+w;if(b<mag(q)+mag(v)+I)continue;
 F x=m+dmul(q-v),y=m+dmul(q+v);assert(!(x<d||y<d||side<x+d||side<y+d));D.push_back({x,y,q,v,i,j});}return D;}
vector<Phase> phases(const Vec (&U)[2]){
 set<F>A{Z},B{Z},C,D; // u,w,u-w,u+w
 for(auto&arm:U)for(auto&p:arm)for(F h:{g,Z-g}){
  A.insert(mod(p.q+h));B.insert(mod(p.v+h));
 }
 for(F t:{dmul(W),Z-dmul(W)}){C.insert(mod(t));D.insert(mod(t));}
 for(auto&arm:U)for(auto&p:arm)for(F h:{d,Z-d}){C.insert(mod(dmul(p.x+p.x-W)+h));D.insert(mod(dmul(p.y+p.y-W)+h));}
 assert(A.size()<=112&&B.size()<=112&&C.size()<=38&&D.size()<=38);
 set<Phase> E;auto add=[&](F u,F w){E.insert({mod(u),mod(w)});};
 for(F a:A){for(F b:B)add(a,b);for(F c:C)add(a,a-c);for(F t:D)add(a,t-a);}
 for(F b:B){for(F c:C)add(c+b,b);for(F t:D)add(t-b,b);}
 for(F c:C)for(F t:D){F u=hf(t+c),w=hf(t-c);add(u,w);add(u+H,w+H);}
 printf("line counts %zu %zu %zu %zu; vertices %zu\n",A.size(),B.size(),C.size(),D.size(),E.size());
 vector<Phase> z;for(F u:{Z,H})for(F w:{Z,H}){z.emplace_back(u,w);E.erase({u,w});}
 z.insert(z.end(),E.begin(),E.end());assert(z.size()<=CAP);return z;
}

// U-left deterministic HK, then Konig certificate.
struct Pick {vector<int> u,dia; int edges=0,matches=0;uint64_t digest=1469598103934665603ULL;
 int size()const{return int(u.size()+dia.size());}
 void feed(unsigned k){digest=(digest^k)*1099511628211ULL;}
};
struct HK{
 vector<int> adj[N]; int l[N],r[676],dist[N],Q[N],lim;
 bool layers(){int b=0,t=0;lim=N+1;for(int i=0;i<N;i++){dist[i]=l[i]<0?0:N+1;if(!dist[i])Q[t++]=i;}
  while(b<t){int i=Q[b++];if(dist[i]>=lim)continue;for(int j:adj[i]){int k=r[j];if(k<0)lim=dist[i]+1;else if(dist[k]==N+1){dist[k]=dist[i]+1;Q[t++]=k;}}}return lim<=N;}
 bool dfs(int i){for(int j:adj[i]){int k=r[j];if(k<0?dist[i]+1==lim:(dist[k]==dist[i]+1&&dfs(k))){l[i]=j;r[j]=i;return true;}}
 dist[i]=N+1;return false;}
 Pick solve(const Vec&U,const Vec&D){Pick p;int m=(int)D.size();assert(m<=676);
  for(auto&a:adj)a.clear();fill_n(l,N,-1);fill_n(r,m,-1);
  for(int j=0;j<m;j++){int x=floorF(D[j].x),y=floorF(D[j].y);
   for(int a=max(0,x-2);a<=min(17,x+1);a++)for(int b=max(0,y-2);b<=min(17,y+1);b++){
    int i=18*a+b;if(cross(U[i],D[j])){adj[i].push_back(j);++p.edges;}
   }
  }
  while(layers()){int start=p.matches;for(int i=0;i<N;i++)if(l[i]<0&&dfs(i))++p.matches;assert(p.matches>start);}
  bool zu[N]={},zd[676]={};int b=0,t=0;
  for(int i=0;i<N;i++)if(l[i]<0){zu[i]=true;Q[t++]=i;}
  while(b<t){int i=Q[b++];for(int j:adj[i])if(j!=l[i]&&!zd[j]){
   zd[j]=true;int k=r[j];assert(k>=0);if(!zu[k]){zu[k]=true;Q[t++]=k;}
  }}
  int ml=0,mr=0,cover=0;
  for(int i=0;i<N;i++){
   if(l[i]>=0){assert(r[l[i]]==i&&binary_search(adj[i].begin(),adj[i].end(),l[i]));++ml;}
   if(zu[i])p.u.push_back(i);else ++cover;
   p.feed((l[i]+1)*2+zu[i]);
   for(int j:adj[i])assert(!zu[i]||zd[j]);
  }
  for(int j=0;j<m;j++){if(r[j]>=0){assert(l[r[j]]==j);++mr;}if(!zd[j])p.dia.push_back(j);else ++cover;p.feed(zd[j]);}
  assert(p.matches==ml&&ml==mr&&mr==cover&&p.size()==N+m-cover);return p;
 }
};
void save(const string&name,F side,F u,F w,const Vec&U,const Vec&D,const Pick&p){
 // Independent all-pair legality (same exact field) without the search broad phase.
 for(int i:p.u)for(int j:p.dia)assert(!cross(U[i],D[j]));
 for(int i:p.dia)for(int j:p.dia)if(i<j)assert(!(mag(D[i].q-D[j].q)<I&&mag(D[i].v-D[j].v)<I));
 FILE*f=fopen((name+".txt").c_str(),"w");assert(f);
 fprintf(f,"%d %d %d %d %d %d %d %d\n",S,side.a,side.b,u.a,u.b,w.a,w.b,p.size());
 auto out=[&](char c,const P&t){fprintf(f,"%c %d %d %d %d %d %d\n",c,t.i,t.j,t.x.a,t.x.b,t.y.a,t.y.b);};
 for(int i:p.u)out('U',U[i]);for(int j:p.dia)out('D',D[j]);assert(fclose(f)==0);
}
void fixture(int a){F side=a?W:Wplus,u=a?H:Z;Vec U=makeU(side,a),D=makeD(side,u,u);Pick p;
 for(int j=0;j<(int)D.size();j++)if(!((a?num(5)+H:num(2))<mag(D[j].q)||(a?num(5)+H:num(9))<mag(D[j].v)))p.dia.push_back(j);
 for(int i=0;i<N;i++){bool clear=true;for(int j:p.dia)if(cross(U[i],D[j]))clear=false;if(clear)p.u.push_back(i);}
 assert(p.dia.size()==size_t(a?144:95)&&p.size()==(a?324:325));save(a?"fixture_C":"fixture_A",side,u,u,U,D,p);
 printf("fixture %c %d U %d D total %d\n",a?'C':'A',(int)p.u.size(),(int)p.dia.size(),p.size());
}

double cpu(){return double(clock())/CLOCKS_PER_SEC;}
int main(){
 setbuf(stdout,nullptr);fixture(0);fixture(1);Vec U[2]={makeU(W,0),makeU(W,1)};auto vertices=phases(U);
 HK hk[2];int best[2]={-1,-1},nd[2]={-1,-1},at[2]={-1,-1};bool hit=false;int count=0;long long edges=0,matches=0;
 FILE*f=fopen("ledger.csv","w");assert(f);
 fprintf(f,"id,ua,ub,wa,wb,D,A_edges,A_match,A_mis,A_usedD,A_cert,C_edges,C_match,C_mis,C_usedD,C_cert\n");
 for(auto phase:vertices){
  if(cpu()>77.0)break;
  auto [u,w]=phase;Vec D=makeD(W,u,w);
  fprintf(f,"%d,%d,%d,%d,%d,%zu",count,u.a,u.b,w.a,w.b,D.size());
  for(int a:{0,1}){
   Pick p=hk[a].solve(U[a],D);int k=p.size(),z=(int)p.dia.size();edges+=p.edges;matches+=p.matches;
   fprintf(f,",%d,%d,%d,%d,%016llx",p.edges,p.matches,k,z,(unsigned long long)p.digest);
   if(k>best[a]||(k==best[a]&&z>nd[a])){best[a]=k;nd[a]=z;at[a]=count;save(a?"best_C":"best_A",W,u,w,U[a],D,p);}
   if(k>=325){hit=true;if(z>325){p.dia.resize(325);p.u.clear();}else p.u.resize(325-z);
    save(a?"candidate_C":"candidate_A",W,u,w,U[a],D,p);printf("RAW 325 arm %d id %d\n",a,count);}
  }
  fputc('\n',f);++count;if(hit)break;
 }
 assert(fclose(f)==0);rusage info{};getrusage(RUSAGE_SELF,&info);
 printf("planned %zu completed %d complete %d raw325 %d verified_graphs %d edges %lld matches %lld\n",vertices.size(),count,count==(int)vertices.size(),hit,2*count,edges,matches);
 printf("A %d (D %d, id %d) C %d (D %d, id %d) CPU %.6f RSS_KiB %ld\n",best[0],nd[0],at[0],best[1],nd[1],at[1],cpu(),info.ru_maxrss);
 return 0;
}
