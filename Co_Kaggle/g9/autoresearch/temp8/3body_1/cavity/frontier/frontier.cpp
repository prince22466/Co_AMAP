#include <bits/stdc++.h>
using namespace std;
// Fixed calibration. x is continuous; dy and bearings have a finite common alphabet.
constexpr int K=13; const double W=3.9395,NEG=-1e18,guard=3e-8,MAXH=sqrt(.5),EPS=1e-10;
struct Pt{double y;int a;};
struct Cell{int n=1; double d[K][K]; Cell(){for(int i=0;i<K;i++)for(int j=0;j<K;j++)d[i][j]=(i==j?0:NEG);} };
struct St{int n=0,id[K]={},A[K]={},sign[K]={};double Y[K]={},X[K]={};Cell b;double rank=0;uint64_t hash=8877;};
double C[6]={1,24./25,24./25,4./5,4./5,sqrt(.5)},S[6]={0,7./25,-7./25,3./5,-3./5,sqrt(.5)},H[6];
vector<double> levels[6];uint64_t mix(uint64_t u){u+=0x9e3779b97f4a7c15ull;u=(u^(u>>30))*0xbf58476d1ce4e5b9ull;u=(u^(u>>27))*0x94d049bb133111ebull;return u^(u>>31);}
double rnd(uint64_t k){return (mix(k)>>11)*(1./9007199254740992.);}
long long calls=0,probes=0,valid=0,retired=0;int arm=0;clock_t t0;
const long long budgets[]={0,1300,5200,12500,23000,34500,47000,61000,75000,86500,94500,100000};
bool halted(long long lim){return calls>=lim||clock()-t0>=120*CLOCKS_PER_SEC;}
void init(){
 for(int a=0;a<6;a++){
  H[a]=.5*(abs(C[a])+abs(S[a])); auto push=[&](double v){if(v>=H[a]-EPS&&v<=W-H[a]+EPS)levels[a].push_back(v);};
  for(int j=0;j<128;j++){push(H[a]+j/32.);push(W-H[a]-j/32.);}
  for(double e:{abs(C[a]),abs(S[a])})for(int j=1;j<=2;j++){push(H[a]+j*e);push(W-H[a]-j*e);}
  sort(levels[a].begin(),levels[a].end());levels[a].erase(unique(levels[a].begin(),levels[a].end(),[](double x,double y){return abs(x-y)<1e-11;}),levels[a].end());
 }
}
struct Interval{double l,r;};
Interval hole(int a,int b,double dy){
 double l=-1e30,r=1e30;
 for(int k:{a,b})for(int j=0;j<2;j++){
  double ux=j?-S[k]:C[k],uy=j?C[k]:S[k];
  double rad=.5*(abs(ux*C[a]+uy*S[a])+abs(-ux*S[a]+uy*C[a])+abs(ux*C[b]+uy*S[b])+abs(-ux*S[b]+uy*C[b]))+guard;
  if(abs(ux)<1e-12){if(abs(uy*dy)>=rad)return {1,0};continue;}
  double p=(-rad-uy*dy)/ux,q=(rad-uy*dy)/ux;if(p>q)swap(p,q);
  l=max(l,p);r=min(r,q);
 }return {l,r};
}
// Close all paths through one new variable; feasibility of the old DBM is invariant.
bool extend(const Cell &D,const double *l,const double *u,Cell &R){
 int n=D.n;double L[K],U[K];
 for(int i=0;i<n;i++){L[i]=U[i]=NEG;for(int j=0;j<n;j++){L[i]=max(L[i],D.d[i][j]+l[j]);U[i]=max(U[i],u[j]+D.d[j][i]);}}
 for(int i=0;i<n;i++)if(L[i]+U[i]>EPS)return false;
 R=D;R.n=n+1;
 for(int i=0;i<n;i++){R.d[i][n]=L[i];R.d[n][i]=U[i];for(int j=0;j<n;j++)R.d[i][j]=max(D.d[i][j],L[i]+U[j]);}R.d[n][n]=0;return true;
}
void commit(Cell &R,double x){
 int n=R.n-1;double X[K];for(int i=0;i<n;i++) X[i]=R.d[0][i];X[n]=x;
 for(int i=0;i<=n;i++)for(int j=0;j<=n;j++)R.d[i][j]=X[j]-X[i];
}
void expire(St &s,double y){
 int m=s.b.n;vector<int> keep{0};for(int i=1;i<m;i++)if(y-s.Y[s.id[i]]<H[s.A[s.id[i]]]+MAXH+2*guard)keep.push_back(i);else retired++;
 if(int(keep.size())==m)return;Cell z;z.n=keep.size();int ids[K];
 for(int i=0;i<z.n;i++){ids[i]=s.id[keep[i]];for(int j=0;j<z.n;j++)z.d[i][j]=s.b.d[keep[i]][keep[j]];}
 for(int i=0;i<z.n;i++)s.id[i]=ids[i];s.b=z;
}
struct Key{int q,a;double y;};
vector<Key> propose(const St&s,int depth){
 vector<Key> out;double last=s.n?s.Y[s.n-1]:0.;
 for(int a=0;a<6;a++){
  auto &g=levels[a];auto it=lower_bound(g.begin(),g.end(),last-EPS);if(it==g.end())continue;int i0=it-g.begin(),i1=g.size()-1;
  vector<pair<int,int>> pool;auto add=[&](int i,int priority){if(i>=i0&&i<=i1&&(!(s.n&&abs(g[i]-last)<EPS&&a<s.A[s.n-1])))pool.push_back({i,priority});};
  // Four physical proposal classes: same course, support-contact heights, wall-course, and dispersed heights.
  add(i0,0);if(!s.n){int alt=i0+1+int(rnd(30+a)*4);add(alt,2);}
  for(int i=0;i<s.n;i++){
   double old=s.Y[i];int b=s.A[i]; double pc[]={0.,.20,.38,.55,.72,.86,1.,H[a]+H[b]+2*guard};
   for(int j=1;j<8;j++){
    int k=lower_bound(g.begin(),g.end(),old+pc[j]-1e-11)-g.begin();
    if(j==7){add(k,1);add(k-1,2);}else {add(k,2);add(k-1,3);}
   }
  }
  if(s.n)add(i1,depth>=8?0:3);
  for(int off=1;off<=min(8,i1-i0);off++){add(i0+off,2);}
  vector<pair<double,int>> scores;sort(pool.begin(),pool.end());
  for(int k=0;k<int(pool.size());){int j=k+1,p=pool[k].second;while(j<int(pool.size())&&pool[j].first==pool[k].first){p=min(p,pool[j].second);j++;}
    int i=pool[k].first;double z=rnd(s.hash ^mix(131*a+503*i+17));double dy=g[i]-last;
    double sc=p*.12+z*.65+max(0.,dy-.95)*1.5;
    scores.push_back({sc,i});k=j;}
  sort(scores.begin(),scores.end());for(int j=0;j<min(10,(int)scores.size());j++)out.push_back({j,a,g[scores[j].second]});
 }
 // Round-robin across candidate heights and bearings, independent of committed and symbolic choices.
 sort(out.begin(),out.end(),[&](Key a,Key b){double u=a.q+rnd(s.hash^mix(a.a+519))*.95, v=b.q+rnd(s.hash^mix(b.a+519))*.95;return u<v;});
 return out;
}
struct Result{double bbox=1e9;St best;};Result levelsbest[12];
bool reconstruct(St s,vector<double>&x){
 Cell full;for(int i=0;i<s.n;i++){
   double l[K],u[K];fill(l,l+K,NEG);fill(u,u+K,NEG);l[0]=H[s.A[i]];u[0]=-(W-H[s.A[i]]);
   for(int j=0;j<i;j++){
    auto h=hole(s.A[j],s.A[i],s.Y[i]-s.Y[j]);if(h.r<h.l)continue;
    if(s.sign[i]&(1<<j))l[j+1]=h.r;else u[j+1]=-h.l;
   }
   Cell z;if(!extend(full,l,u,z))return false;
   if(arm)commit(z,s.X[i]);full=z;
 }x.clear();for(int i=1;i<full.n;i++)x.push_back(full.d[0][i]);return true;
}
double bbox(const St&s,const vector<double>&x){double l=1e50,b=l,r=-l,t=-l;for(int i=0;i<s.n;i++){double h=H[s.A[i]];l=min(l,x[i]-h);r=max(r,x[i]+h);b=min(b,s.Y[i]-h);t=max(t,s.Y[i]+h);}return max(r-l,t-b);}
void eval(St &q,vector<St>&out){
 valid++;int n=q.n,a=q.A[n-1];double top=0,sy=0,angle=0;
 for(int j=0;j<n;j++){top=max(top,q.Y[j]+H[q.A[j]]);sy+=q.Y[j];angle+=(q.A[j]!=0);}
 // Rank by occupied height and center moment, with deterministic diversity independent of arm.
 q.rank=top+.13*sy/n+.014*abs(angle-n*.42)+.24*rnd(q.hash^0xa12);
 out.push_back(q);
 if(n>=8){vector<double>x;if(!reconstruct(q,x))throw runtime_error("traceback mismatch");double b=bbox(q,x);if(b<levelsbest[n].bbox){levelsbest[n].bbox=b;levelsbest[n].best=q;}}
}
void attempt(const St&old,Key p,vector<St>&out,long long lim){
 if(halted(lim))return;
 St s=old;expire(s,p.y);int n=s.n,m=s.b.n;int a=p.a;
 double l[K],u[K];fill(l,l+K,NEG);fill(u,u+K,NEG);l[0]=H[a];u[0]=-(W-H[a]);
 struct Ed{int k,j;double l,r;bool force;};vector<Ed>edges;
 for(int k=1;k<m;k++){
  int j=s.id[k];auto h=hole(s.A[j],a,p.y-s.Y[j]);if(h.r<h.l)continue;
  edges.push_back({k,j,h.l,h.r,abs(s.Y[j]-p.y)<EPS&&a==s.A[j]});
 }
 probes++;
 function<void(int,int)> rec=[&](int kk,int mask){
   if(halted(lim))return;
   if(kk==(int)edges.size()){
    calls++;Cell z;if(!extend(s.b,l,u,z))return;
    St q=s; q.b=z;q.id[m]=n;q.n=n+1;q.A[n]=a;q.Y[n]=p.y;q.sign[n]=mask;
    q.hash=mix(s.hash^mix((uint64_t)llround(p.y*1e9)+101*a+100003ull*mask));q.X[n]=NAN;
    if(arm){double ll=z.d[0][m],rr=-z.d[m][0],fraction=rnd(q.hash^0x6bb2); // deterministic low/high/mid witness, no hindsight
      double x=fraction<.12?(ll+rr)*.5:(fraction<.56?ll:rr);q.X[n]=x;commit(q.b,x);}
    eval(q,out);return;
   }
   auto e=edges[kk];int k=e.k;bool rf=rnd(s.hash^mix(kk+969))>.5;
   for(int idx=0;idx<2;idx++){
    bool right=idx?(!rf):rf;if(!right&&e.force)continue;
    if(halted(lim))return;
    if(right){l[k]=e.r;bool ok=true;for(int z=0;z<m;z++)if(l[k]+u[z]+s.b.d[z][k]>EPS){ok=false;break;}if(ok)rec(kk+1,mask|(1<<e.j));else calls++;l[k]=NEG;}
    else{u[k]=-e.l;bool ok=true;for(int z=0;z<m;z++)if(l[z]+u[k]+s.b.d[k][z]>EPS){ok=false;break;}if(ok)rec(kk+1,mask);else calls++;u[k]=NEG;}
   }
 };rec(0,0);
}
int fixture(){
 Cell d, z;double l[K],u[K];
 auto clear=[&](){fill(l,l+K,NEG);fill(u,u+K,NEG);l[0]=.5;u[0]=-4.;};
 clear();if(!extend(d,l,u,z))return 3;d=z; // k
 clear();u[1]=1;if(!extend(d,l,u,z))return 3;d=z; // a left of k
 clear();l[1]=1;l[2]=1;if(!extend(d,l,u,z))return 3;d=z; // b right of k and a
 St st;st.n=3;st.b=d;
 st.Y[0]=.5;st.Y[1]=st.Y[2]=1.29;for(int i=1;i<=3;i++)st.id[i]=i-1;
 expire(st,2.19);if(st.b.n!=3||st.b.d[1][2]<1.999999)return 4;
 auto fix=[&](double A,double B){fill(l,l+K,NEG);fill(u,u+K,NEG);l[0]=u[0]=0;
 if(A>=0){l[1]=-A;u[1]=A;}if(B>=0){l[2]=-B;u[2]=B;}return extend(st.b,l,u,z);};
 if(!fix(.9,3.1)||!fix(1.2,-1)||!fix(-1,2.8)||fix(1.2,2.8))return 5;
 cout<<"fixture true crossing_ids=2 expired_middle=1 minimum_b_minus_a="<<st.b.d[1][2]<<" positive_joint=1 negative_each_marginal=1 negative_joint=0"<<endl;
 return 0;
}
int main(int argc,char**argv){
 if(argc!=2)return 2;t0=clock();init();if(string(argv[1])=="--fixture")return fixture();arm=stoi(argv[1]);vector<St> beam(1);
 for(int dep=1;dep<=11&&!beam.empty();dep++){
  vector<vector<Key>> births;for(auto&s:beam)births.push_back(propose(s,dep));
  vector<St> out;for(int r=0;r<60&&!halted(budgets[dep]);r++)for(int i=0;i<(int)beam.size()&&!halted(budgets[dep]);i++)if(r<(int)births[i].size())attempt(beam[i],births[i][r],out,budgets[dep]);
  stable_sort(out.begin(),out.end(),[](auto&a,auto&b){return a.rank<b.rank;});
  beam.clear();set<uint64_t> seen;map<array<int,4>,int> counts;
  for(auto &s:out){int nt=0;for(int k=0;k<s.n;k++)nt+=s.A[k]!=0;array<int,4>bin{int(s.Y[s.n-1]*5),nt,s.A[s.n-1],s.b.n};
   if(!seen.insert(s.hash).second||counts[bin]++>=5)continue;beam.push_back(s);if(beam.size()>=128)break;}
  cout<<"depth "<<dep<<" valid "<<out.size()<<" parents_kept "<<beam.size()<<" attempts "<<calls<<"\n";
 }
 cout<<setprecision(17);for(int n=8;n<=11;n++){auto &r=levelsbest[n];if(r.bbox>100)continue;vector<double>x;reconstruct(r.best,x);cout<<"retained "<<n<<" bbox "<<r.bbox<<"\n";
  for(int j=0;j<n;j++){int a=r.best.A[j];cout<<n<<","<<j<<","<<x[j]<<","<<r.best.Y[j]<<","<<atan2(S[a],C[a])<<"\n";}}
 cout<<"work "<<calls<<" births "<<probes<<" legal "<<valid<<" expired "<<retired<<"\n";
}
