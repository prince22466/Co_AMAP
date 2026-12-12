#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
constexpr double PI=3.1415926535897932384626433832795,GUARD=3e-8;
struct P {double x,y,a,c,s;int shell;};
using A=vector<P>;
struct Reg {int width,arm,index;A q;vector<int> chosen;double credit=0;vector<int> cover;};
double fold(double a){return abs(remainder(a,PI/2));}
double credit(double a){auto x=fold(a),w=cos(x)+sin(x);return (w-1)/(w+1);}
double deficit(const P&a,const P&b){
 double x=b.x-a.x,y=b.y-a.y;if(abs(x)>1.414214||abs(y)>1.414214||x*x+y*y>2.00000012)return -1.;
 double h=.5*(1+abs(a.c*b.c+a.s*b.s)+abs(a.c*b.s-a.s*b.c));
 return h-max(max(abs(x*a.c+y*a.s),abs(y*a.c-x*a.s)),max(abs(x*b.c+y*b.s),abs(y*b.c-x*b.s)));
}
P pose(double x,double y,double g,double W,int s){
 double h=.5*(abs(sin(g))+abs(cos(g))),cap=W/2-h-1.6e-6;
 return {clamp(x,-cap,cap),clamp(y,-cap,cap),g,cos(g),sin(g),s};
}
P path(double a,double r,double lax,double phase,double W,int k,double ox,double oy,double amp){
 double b=a-r, ar=r>1e-10?max(.035,r-lax):0., L=2*b+ar*(PI/2);
 assert(L>0);
 double t=4*L*(phase-floor(phase));
 int quad=min(3,int(t/L));double p=t-quad*L;
 double x,y,phi;
 if(p<2*b || r==0){x=a;y=-b+p;phi=PI/2;}
 else{double ang=(p-2*b)/ar;x=b+r*cos(ang);y=b+r*sin(ang);phi=ang+PI/2;}
 for(int j=0;j<quad;j++){swap(x,y);x=-x;}
 phi+=quad*PI/2;
 phi+=amp*sin(8*PI*phase);
 return pose(x+ox,y+oy,phi,W,k);
}
vector<int> clique_cover(const vector<bitset<348>>& E, int variant){
 const int n=E.size();int id=0;vector<int> label(n,-1);
 bitset<348> left;for(int i=0;i<n;i++)left.set(i);
 const int spin=1+37*variant;
 auto choose=[&](bitset<348> pool,int rotate){
  int i=-1;unsigned score=0;
  for(int t=0;t<n;t++){
    int j=(t+rotate)%n;if(!pool[j])continue;
    auto d=(E[j]&left).count();
    if(i<0||d>score){i=j;score=d;}
  }return i;
 };
 while(left.any()){
  int seed=choose(left,(id*spin+variant*17)%n);
  left.reset(seed);label[seed]=id;
  auto common=E[seed]&left;
  while(common.any()){
   int j=choose(common,(id*spin+seed)%n);
   label[j]=id;left.reset(j);common&=E[j]&left;
  }
  id++;
 }
 return label;
}
void greedy(Reg &reg,int tries){
 auto &p=reg.q;int n=p.size();vector<vector<int>> E(n);
 vector<bitset<348>> strong(n);
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
  double gap=deficit(p[i],p[j]);
  if(gap>-GUARD){E[i].push_back(j);E[j].push_back(i);}
  if(gap>GUARD){strong[i].set(j);strong[j].set(i);}
 }
 int best=INT_MAX;
 for(int k=0;k<4;k++){
   auto C=clique_cover(strong,k);int m=1+*max_element(C.begin(),C.end());if(m<best){reg.cover=move(C);best=m;}
 }
 mt19937_64 rng(82254814+1973671*reg.index); uniform_real_distribution<double> U(0,1);
 double ci[348];for(int i=0;i<n;i++)ci[i]=credit(p[i].a);
 for(int z=0;z<tries;z++){
   bool on[348];double rank[348];int d[348];for(int i=0;i<n;i++){on[i]=true;d[i]=E[i].size();rank[i]=U(rng);}
   vector<int> chosen;double c=0;
   // Peel maximum-deficit vertices or repeatedly admit min-degree vertices.
   if(z%2==0){
    while(true){
     int i=-1;for(int j=0;j<n;j++)if(on[j]&&d[j]>0&&(i<0||d[i]-0.36*rank[i]-2*ci[i]<d[j]-0.36*rank[j]-2*ci[j]))i=j;
     if(i<0)break;
     on[i]=false;for(int h:E[i])d[h]--;
    }
    for(int i=0;i<n;i++)if(on[i]){chosen.push_back(i);c+=ci[i];}
   }else{
    auto remove=[&](int i){on[i]=false;for(int h:E[i])d[h]--;};
    while(true){
     int i=-1;for(int j=0;j<n;j++)if(on[j]&&(i<0||d[i]+.36*rank[i]-2*ci[i]>d[j]+.36*rank[j]-2*ci[j]))i=j;
     if(i<0)break;
     chosen.push_back(i);c+=ci[i];remove(i);for(int h:E[i])if(on[h])remove(h);
    }
   }
   if(chosen.size()>reg.chosen.size()||(chosen.size()==reg.chosen.size()&&c>reg.credit)){reg.chosen=chosen;reg.credit=c;}
 }
}
Reg gen(int j,int w,int arm,double W){
 Reg ret{w,arm,j,{},{},0,{}};
 mt19937_64 rng(681169183+1347987*j);uniform_real_distribution<double> U(0,1);
 auto r=[&](){return U(rng);};
 int family=j%8;
 double outer=W/2-.5-(family==0?4e-6:.14*r());
 double pitch=(family<3?.965:family<6?.915:.87)+.095*r();
 double cr=(family<3?.08:family<6?.20:.36)+.18*r();
 double powr=2.*(r()-.5);
 double lax=.14+.46*r(),deviation=.006+.12*r(),amp=.018+.073*r();
 double offsets=.07*r(),base=r();
 for(int k=0;k<8;k++){
  double a=outer-k*pitch+deviation*sin(2*PI*(base+.23*k))*(k>0?1.:0.);
  if(a<.14)break;
  double ratio=arm==0?clamp(cr*pow(a/outer,powr),.045,.92):(arm==1?1.:0.);
  double rad=ratio*a;
  double Q=2*(a-rad)+(PI/2)*(rad>1e-10?max(.035,rad-lax):0.);
  int m=max(1,int(floor(4*Q))+(family%3)-1);
  if(k==0&&family==0)m=max(1,4*(int(floor(2*a)))+4);
  double phase=r()/(m>0?m:1)+base/4.;
  double offx=k==0?0:offsets*cos(2*PI*(base+.31*k)),offy=k==0?0:offsets*sin(2*PI*(base+.31*k));
  for(int z=0;z<m;z++){
   double bearingmod=arm==2?.025*amp:amp;
   ret.q.push_back(path(a,rad,lax,phase+double(z)/m,W,k,offx,offy,bearingmod*(k%2==0?1.:-1.)));
  }
 }
 ret.q.push_back(pose(0,0,0,W,8));
 assert(ret.q.size()<348);
 greedy(ret,3);
 return ret;
}
bool cmp(const Reg&a,const Reg&b){
 if(a.chosen.size()!=b.chosen.size())return a.chosen.size()>b.chosen.size();
 if(a.credit!=b.credit)return a.credit>b.credit;
 return a.index<b.index;
}
void dump(ostream&o,Reg& f){
 o<<f.index<<" "<<f.q.size()<<" "<<f.chosen.size()<<" "<<f.credit<<" "<<1+*max_element(f.cover.begin(),f.cover.end())<<"\n";
 vector<bool> c(f.q.size());for(int i:f.chosen)c[i]=true;
 for(size_t i=0;i<f.q.size();i++){auto a=f.q[i];o<<a.x<<" "<<a.y<<" "<<a.a<<" "<<a.shell<<" "<<c[i]<<" "<<f.cover[i]<<"\n";}
}
int main(int argc,char **argv){
 ofstream out(argv[1]);out<<setprecision(17);
 int n=stoi(argv[2]);
 const double W[2]={13.999999,13.992};
 for(int h=0;h<2;h++)for(int arm=0;arm<3;arm++){
  vector<Reg> v(n);
 #pragma omp parallel for schedule(dynamic,4) num_threads(2)
  for(int j=0;j<n;j++)v[j]=gen(j,h,arm,W[h]);
  sort(v.begin(),v.end(),cmp);
  int maxbank=0,maxcover=-1,proof=-1;map<int,int> histogram;
  for(int j=0;j<n;j++){
    auto&r=v[j];maxbank=max(maxbank,int(r.q.size()));
    int u=1+*max_element(r.cover.begin(),r.cover.end());histogram[u]++;
    if(u>maxcover){maxcover=u;proof=j;}
  }
  vector<int> chosen;
  for(int j=0;j<12;j++)chosen.push_back(j);
  // Credit-stratified finalist: don't let raw count alone suppress a real winding.
  vector<int> ix(n);iota(ix.begin(),ix.end(),0);
  sort(ix.begin(),ix.end(),[&](int i,int j){double A=v[i].credit+.13*v[i].chosen.size(),B=v[j].credit+.13*v[j].chosen.size();return A==B?i<j:A>B;});
  for(int j=0;j<4;j++)if(find(chosen.begin(),chosen.end(),ix[j])==chosen.end())chosen.push_back(ix[j]);
  if(find(chosen.begin(),chosen.end(),proof)==chosen.end())chosen.push_back(proof);
  out<<h<<" "<<arm<<" "<<n<<" "<<v[0].chosen.size()<<" "<<maxbank<<" "<<chosen.size()<<" "<<maxcover<<"\n";
  for(auto [k,count]:histogram)out<<k<<":"<<count<<" ";out<<"\n";
  for(int j:chosen)dump(out,v[j]);
  out.flush();
  cerr<<"width "<<h<<" arm "<<arm<<" maxbank "<<maxbank<<" greedy "<<v[0].chosen.size()<<" upper "<<maxcover<<"\n";
 }
 return 0;
}
