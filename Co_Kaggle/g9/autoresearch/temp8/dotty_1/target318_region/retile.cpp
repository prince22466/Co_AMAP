#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
constexpr double PI=3.1415926535897932384626433832795, EPS=3e-8;
struct P {double x,y,a,c,s,h; int id;};
using All=vector<P>;
struct Reg {int ai,bi,host,hx,hy,mirror,rot,mode; double theta,x,y;};
struct Win {int count=-1, part=0, dir=-1, cutoff=-1; Reg r{};};
bool better(Win a,Win b){return tie(a.count,a.part)>tie(b.count,b.part);}
P po(double x,double y,double a,int id){double c=cos(a),s=sin(a);return {x,y,a,c,s,.5*(fabs(c)+fabs(s)),id};}
array<All,2> src;
array<double,5> ashx={0.,-.015,.015,0.,0.};
array<double,5> ashy={0.,0.,0.,-.015,.015};
struct Ad {
 vector<int> g[324];
 vector<int> ma,mb,dist,w;
 int na,nb;
 Ad(int a,int b):ma(a,-1),mb(b,-1),dist(b,-1),na(a),nb(b){}
 bool bfs(){
  w.clear();bool free=false;
  for(int j=0;j<nb;j++){dist[j]=-1;if(mb[j]<0){dist[j]=0;w.push_back(j);}}
  for(size_t p=0;p<w.size();p++) {int j=w[p];for(int i:g[j]){
   int h=ma[i]; if(h<0)free=true;else if(dist[h]<0){dist[h]=dist[j]+1;w.push_back(h);}
  }} return free;
 }
 bool dfs(int j){for(int i:g[j]){
  int h=ma[i];if(h<0||(dist[h]==dist[j]+1&&dfs(h))){ma[i]=j;mb[j]=i;return true;}
 } dist[j]=-1;return false;}
 int match(){int z=0;while(bfs())for(int j=0;j<nb;j++)if(mb[j]<0&&dfs(j))z++;return z;}
 vector<int> chooseB(){
  bfs(); vector<int> z;for(int j=0;j<nb;j++)if(dist[j]>=0)z.push_back(j);return z;
 }
};
bool coll(const P&a,const P&b,double dx,double dy){
 double R=dx*dx+dy*dy;
 if(R>1.999999999999)return false;
 if(R<.99999988)return true;
 double r=.5*(1+fabs(a.c*b.c+a.s*b.s)+fabs(a.c*b.s-a.s*b.c))-EPS;
 return max(fabs(dx*a.c+dy*a.s),fabs(dy*a.c-dx*a.s))<r &&
 max(fabs(dx*b.c+dy*b.s),fabs(dy*b.c-dx*b.s))<r;
}
All host(int a,int j,double H){
 All v;for(auto u:src[a]){
  u.x+=ashx[j];u.y+=ashy[j];
  if(max(fabs(u.x),fabs(u.y))+u.h<H+EPS)v.push_back(u);
 }return v;
}
All trans(int b,int mirror,int rot,double theta){
 All a;
 auto c=cos(theta),s=sin(theta);
 for(auto u:src[b]){
  if(mirror){u.y=-u.y;u.a=-u.a;}
  for(int i=0;i<rot;i++){swap(u.x,u.y);u.x=-u.x;}
  a.push_back(po(c*u.x-s*u.y,s*u.x+c*u.y, u.a+rot*(PI/2)+theta,u.id));
 }
 return a;
}
struct Pos {double x,y;};
vector<Pos> shifts(const All &A,const All &B){
 vector<Pos> z;
 // Registration bank: uniform translations + independent phase contacts,
 // preserving locally aligned axis banks even when they lie on opposite sides.
 for(int i=-12;i<=12;i++)for(int j=-12;j<=12;j++)z.push_back({i*.105,j*.105});
 set<pair<int,int>> bins;
 for(auto &a:A)if(a.h<.506)for(auto &b:B)if(b.h<.518){
  double x=a.x-b.x,y=a.y-b.y;
  if(max(fabs(x),fabs(y))>1.255)continue;
  if(bins.insert({llround(x*160),llround(y*160)}).second)z.push_back({x,y});
 }
 return z;
}
Ad graph(const All&A,const All&B,const vector<int>* cells){
 Ad h(A.size(),B.size());
 for(int j=0;j<(int)B.size();j++){
  auto &b=B[j];int x=floor(b.x)+12,y=floor(b.y)+12;
  for(int xx=x-2;xx<=x+2;xx++)for(int yy=y-2;yy<=y+2;yy++)if(xx>=0&&xx<26&&yy>=0&&yy<26){
   for(int i:cells[xx*26+yy]){
    auto&a=A[i];if(coll(a,b,a.x-b.x,a.y-b.y))h.g[j].push_back(i);
   }
  }
 }return h;
}
All wall(const All &B,double H,double x,double y){
 All v;
 for(auto b:B){b.x+=x;b.y+=y;if(max(fabs(b.x),fabs(b.y))+b.h<H+EPS)v.push_back(b);}
 return v;
}
void grid(const All&A,vector<int>* c){
 for(int i=0;i<(int) A.size();i++)c[(int(floor(A[i].x))+12)*26+(int(floor(A[i].y))+12)].push_back(i);
}
const int DX[]={1,0,1,1,-1,0,-1,-1},DY[]={0,1,1,-1,0,-1,-1,1};
void graft(Ad &g, const All&B, const Reg &r, Win &best){
 int order[324];iota(order,order+g.nb,0);
 for(int k=0;k<8;k++){
  sort(order,order+g.nb,[&](int a,int b){
   double x=B[a].x*DX[k]+B[a].y*DY[k],y=B[b].x*DX[k]+B[b].y*DY[k];
   return x==y?a<b:x<y;
  });
  bool gone[324]{};int absent=0;
  for(int i=0;i<g.nb;i++){
   for(int j:g.g[order[i]])if(!gone[j]){gone[j]=true;absent++;}
   if(i+1<40||absent<40||g.na-absent<55)continue;
   Win z{g.na-absent+i+1,i+1,k,i+1,r};z.r.mode=1;
   if(better(z,best))best=z;
  }
 }
}
void outwin(ostream &o,Win w,double H){
 o<<w.count<<" "<<w.part<<" "<<w.dir<<" "<<w.cutoff<<" ";
 auto r=w.r;
 o<<r.ai<<" "<<r.bi<<" "<<r.host<<" "<<r.mirror<<" "<<r.rot<<" "<<r.mode<<" "<<r.theta<<" "<<r.x<<" "<<r.y<<"\n";
 if(w.count<0)return;
 All A=host(r.ai,r.host,H),B=wall(trans(r.bi,r.mirror,r.rot,r.theta),H,r.x,r.y);vector<int> c[26*26];grid(A,c);
 Ad g=graph(A,B,c); int M=g.match();
 o<<A.size()<<" "<<B.size()<<" "<<M<<"\n";
 vector<int> sel,control;
 if(w.dir>=0){
  sel.resize(B.size());iota(sel.begin(),sel.end(),0);
  sort(sel.begin(),sel.end(),[&](int a,int b){
   double x=B[a].x*DX[w.dir]+B[a].y*DY[w.dir],y=B[b].x*DX[w.dir]+B[b].y*DY[w.dir];
   return x==y?a<b:x<y;
  });sel.resize(w.cutoff);
 }else sel=g.chooseB();
 bool gone[324]{};
 for(int h:sel)for(int i:g.g[h])gone[i]=true;
 for(size_t j=0;j<A.size();j++)if(!gone[j])o<<0<<" "<<A[j].id<<" "<<A[j].x<<" "<<A[j].y<<" "<<A[j].a<<"\n";
 for(int j:sel)o<<1<<" "<<B[j].id<<" "<<B[j].x<<" "<<B[j].y<<" "<<B[j].a<<"\n";
 o<<"END\n";
}
int main(int argc,char**argv){
 ifstream f(argv[1]);ofstream o(argv[2]);o<<setprecision(17);
 for(int k=0;k<2;k++){
  int n;f>>n;for(int i=0;i<n;i++){double x,y,a;f>>x>>y>>a;src[k].push_back(po(x,y,a,i));}
 }
 // Donor 307 has separated lobes, donor 308 a continuous, diagonal cross;
 // same-donor control has equal number of opposite registrations.
 vector<double> angles={0.,-.015,.015,-.0375,.0375,-.083,.083,-.18,.18,-.34,.34};
 const long ex=2*2*5*2*4*angles.size();
 for(double L: {17.9844,17.999999}){
  double H=L/2;
  array<Win,4> best{};
  long trials[2]{},caps[2][330]{},cand[2]{};
  vector<array<Win,4>> history(ex);
  vector<array<long,2>> numbers(ex);
  vector<array<long,325>> histogram(ex);
 #pragma omp parallel for schedule(dynamic,2) num_threads(2)
  for(long ix=0;ix<ex;ix++){
   int i=ix;int a=i%2;i/=2;int same=i%2;i/=2;int h=i%5;i/=5;int mirror=i%2;i/=2;int rot=i%4;i/=4;double angle=angles[i];
   int b=same?a:1-a;
   All A=host(a,h,H),B=trans(b,mirror,rot,angle);vector<int> c[26*26];grid(A,c);
   auto Z=shifts(A,B);
   for(auto z:Z){
    // Identical same-donor replay is an identity positive control only,
    // not a claimed mixed replacement.
    All v=wall(B,H,z.x,z.y);Ad g=graph(A,v,c);
    int M=g.match(),upper=g.na+g.nb-M;
    histogram[ix][upper]++;
    Win w{upper,0,-1,-1,{a,b,h,0,0,mirror,rot,0,angle,z.x,z.y}};
    if(better(w,history[ix][0]))history[ix][0]=w;
    // A cut is never better than the unconstrained upper bound.
    if(upper>=history[ix][1].count){
     graft(g,v,w.r,history[ix][1]);numbers[ix][1]++;
    }
    numbers[ix][0]++;
   }
  }
  for(long ix=0;ix<ex;ix++){
   int same=(ix/2)%2;
   for(int j=0;j<2;j++) if(better(history[ix][j],best[2*same+j]))best[2*same+j]=history[ix][j];
   trials[same]+=numbers[ix][0];cand[same]+=numbers[ix][1];
   for(int j=0;j<325;j++)caps[same][j]+=histogram[ix][j];
  }
  o<<"WIDTH "<<L<<"\n";
  for(int k=0;k<2;k++){
   o<<trials[k]<<" "<<cand[k]<<"\n";for(int j=0;j<325;j++)if(caps[k][j])o<<j<<":"<<caps[k][j]<<" ";o<<"\n";
   outwin(o,best[2*k],H);outwin(o,best[2*k+1],H);
  }
  o.flush();
  cerr<<"width "<<L<<" complete; capacity "<<best[0].count<<" cut "<<best[1].count<<" control cap "<<best[2].count<<" cut "<<best[3].count<<"\n";
 }
}
