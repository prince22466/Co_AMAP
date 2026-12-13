// Fit full-sized squares from simultaneous support-line contacts; allow bounded cut/regrowth.
#define main archived_pressure_main
#include "pressure_replica.cpp"
#undef main
#include <unordered_set>
#include <queue>
constexpr double P=1.6e-7;
constexpr double EPS=2e-8;
struct Line{double x,y,r;};
struct Candidate{Pose p;uint64_t cut;double score;};
struct Node{vector<Pose> p;int credit=0;double score=0.;};
XY g(Pose p){double c=cos(p.t),s=sin(p.t);return {p.x,p.y,c,s,.5*(fabs(c)+fabs(s))};}
uint64_t code(double x,double y,double a){
  uint64_t j=(uint64_t)llround(x*1e6), k=(uint64_t)llround(y*1e6),l=(uint64_t)(100000+llround(a*1e5));
  return (j<<41)^(k<<18)^l;
}
uint64_t sig(const vector<Pose>&x){
  vector<uint64_t> z;z.reserve(x.size());
  for(auto p:x)z.push_back(code(p.x,p.y,p.t));
  sort(z.begin(),z.end());
  uint64_t q=1469598103934665603ULL;
  for(auto w:z)q=(q^w)*1099511628211ULL;
  return q;
}
double uniform(RNG&r){return uni(r);}
Node initial(int mode,double L,int trial){
  vector<Pose> p;
  const double a=.5+P,b=L-.5-P;
  if(mode==0||mode==1){
    p={{a,a,0.},{a,b,0.},{b,a,0.}};
    if(mode==1)p.push_back({L*.60,L*.60,0.});
    return {p,0,0.};
  }
  if(trial%4==0){
    p={{a,a,0.},{a+1.+P,a,0.},{a,a+1.+P,0.}};
  }else if(trial%4==1){
    const double b1=2.707109,P0=L*.5-b1*.5;
    p={{P0+.5,P0+.5,0.},{P0+b1-.5,P0+.5,0.},
       {P0+.5,P0+b1-.5,0.},{P0+b1-.5,P0+b1-.5,0.},
       {L*.5,L*.5,PI*.25}};
  }else if(trial%4==2){
    double t=PI/(trial%8<4?12.:8.);
    double c=cos(t),s=sin(t),q=1+P;
    for(double x:{-.5*q,.5*q})for(double y:{-.5*q,.5*q})
      p.push_back({L*.5+x*c-y*s,L*.5+x*s+y*c,t});
  }else{
    double t=PI/6.,d=1.+P,h=.5*(cos(t)+sin(t));
    for(int k=0;k<4;k++)p.push_back({L-h-P-k*d*cos(t),h+P+k*d*sin(t),-t});
  }
  int turns=trial%4;
  for(auto &site:p){
    for(int k=0;k<turns;k++){double x=site.x;site.x=L-site.y;site.y=x;site.t=wrap(site.t+PI*.5);}
    if(trial%3==2){site.x=L-site.x;site.t=wrap(PI-site.t);}
  }
  return {p,0,0.};
}
bool legal(const vector<Pose>&p,double L){
  for(int i=0;i<(int)p.size();i++){
    XY a=g(p[i]);if(min(min(a.x,a.y),min(L-a.x,L-a.y))<a.wall+EPS)return false;
    for(int j=0;j<i;j++)if(gap(a,g(p[j]))<EPS)return false;
  }
  return true;
}
pair<vector<Candidate>,vector<Candidate>> bank(const Node&q,double L,int trial,bool allow,long long &tested){
  vector<XY> old;for(Pose zz:q.p)old.push_back(g(zz));
  vector<Candidate> add,kick,corner_witness;
  unordered_set<uint64_t> seen;
  const int cap=18;
  auto push=[&](vector<Candidate>& bank,Candidate item){
    bank.push_back(item);
    sort(bank.begin(),bank.end(),[](auto a,auto b){return a.score>b.score;});
    if(bank.size()>cap)bank.resize(cap);
  };
  const vector<double> angles={0.,PI/12.,-PI/12.,PI/8.,-PI/8.,PI/6.,-PI/6.,PI/4.};
  for(double a:angles){
    const double c=cos(a),s=sin(a),h=.5*(fabs(c)+fabs(s));
    vector<Line> lines;
    auto line=[&](double u,double v,double rhs){
      if(u< -1e-10||(fabs(u)<1e-10&&v<0.)){u=-u;v=-v;rhs=-rhs;}
      for(auto z:lines)if(fabs(z.x-u)<1e-7&&fabs(z.y-v)<1e-7&&fabs(z.r-rhs)<2e-7)return;
      lines.push_back({u,v,rhs});
    };
    line(1.,0.,h+P);line(1.,0.,L-h-P);line(0.,1.,h+P);line(0.,1.,L-h-P);
    for(auto b:old){
      double half=.5*(1+fabs(c*b.c+s*b.s)+fabs(c*b.s-s*b.c))+P;
      for(auto l:{Line{b.c,b.s,0.},Line{-b.s,b.c,0.},Line{c,s,0.},Line{-s,c,0.}}){
        double r=l.x*b.x+l.y*b.y;
        line(l.x,l.y,r+half);line(l.x,l.y,r-half);
      }
    }
    for(int i=0;i<(int)lines.size();i++)for(int j=0;j<i;j++){
      auto v=lines[i],w=lines[j];
      double d=v.x*w.y-v.y*w.x;
      if(fabs(d)<1e-5)continue;
      double x=(v.r*w.y-v.y*w.r)/d,y=(v.x*w.r-v.r*w.x)/d;
      if(min(min(x,y),min(L-x,L-y))<h+EPS)continue;
      if(!seen.insert(code(x,y,a)).second)continue;
      tested++;
      XY b{x,y,c,s,h};uint64_t mask=0;int blockers=0;double touch=0.;
      for(int k=0;k<(int)old.size();k++){
        auto z=old[k];double dx=x-z.x,dy=y-z.y;
        if(dx*dx+dy*dy>2.05)continue;
        double ff=gap(b,z);
        if(ff<EPS){
          mask|=(1ULL<<k);blockers++;
          if(blockers>2)break;
        }else if(ff<.03){touch+=1.;}
        else if(ff<.14){touch+=.15;}
      }
      if(blockers>2)continue;
      double walls=(min(x,L-x)-h<.04)+(min(y,L-y)-h<.04);
      double rx=((trial&1)?L-x:x)/L,ry=((trial&2)?L-y:y)/L;
      double taper=.5*sin((x*.47+y*.83)+.39*trial);
      double score=1.3*touch+1.10*walls-.6*rx-.33*ry+taper+((trial%3==0)?-.32*fabs(a):.18*fabs(a));
      if(blockers==0)push(add,{{x,y,a},0,score});
      else if(allow && touch+walls>=1.0){
        Candidate z={{x,y,a},mask,score-.20*blockers};
        bool exact_corner=min(x,L-x)-h<3e-7 && min(y,L-y)-h<3e-7;
        if(exact_corner && fabs(a)<1e-12 && blockers==1){
          auto old0=old[__builtin_ctzll(mask)];
          if(hypot(x-old0.x,y-old0.y)>.07)push(corner_witness,z);
        }else push(kick,z);
      }
    }
  }
  corner_witness.insert(corner_witness.end(),kick.begin(),kick.end());
  return {add,corner_witness};
}
bool order(const Node&a,const Node&b){
  double A=a.p.size()+a.credit*.84+a.score*.005, B=b.p.size()+b.credit*.84+b.score*.005;
  if(A!=B)return A>B;
  return sig(a.p)<sig(b.p);
}
int main(int argc,char**argv){
  if(argc!=9)return 2;
  int mode=stoi(argv[1]),target=stoi(argv[2]),trial=stoi(argv[3]),cut=stoi(argv[4]),cap=stoi(argv[5]);double L=stod(argv[6]);string fn=argv[7];int width=stoi(argv[8]);
  Node seed=initial(mode,L,trial);
  if(!legal(seed.p,L)){cerr<<"illegal seed\n";return 3;}
  vector<Node> open{seed};
  unordered_set<uint64_t> visited{sig(seed.p)};
  long long evals=0;
  int calls=0,cuts=0,repay=0;
  int net_recovery=0,cut_plateau=0;
  Node best=seed;
  for(int z=0;z<cap && !open.empty()&&(int)best.p.size()<target;z++){
    sort(open.begin(),open.end(),order);
    Node v=open.front();open.erase(open.begin());
    calls++;
    auto [A,C]=bank(v,L,trial,cut&&v.credit==0,evals);
    int plain=0;
    for(auto a:A){
      Node n=v;n.p.push_back(a.p);n.credit=max(0,n.credit-1);n.score=a.score;
      if(!visited.insert(sig(n.p)).second)continue;
      if(v.credit && !n.credit)repay++;
      if(n.p.size()>best.p.size())best=n;
      if((int)best.p.size()>=target)break;
      open.push_back(n);
      if(++plain>=width)break;
    }
    if(cut && (!plain||z%7==6) && v.credit==0){
      int done=0;
      for(auto a:C){
        Node n;
        for(int h=0;h<(int)v.p.size();h++)if(!(a.cut>>h&1ULL))n.p.push_back(v.p[h]);
        n.p.push_back(a.p);n.credit=v.p.size()+1-n.p.size();n.score=a.score;
        if(!visited.insert(sig(n.p)).second)continue;
        open.push_back(n);cuts++;
        if(++done>=width)break;
      }
    }
    sort(open.begin(),open.end(),order);
    if(open.size()>52)open.resize(52);
  }
  if(!legal(best.p,L)){cerr<<"invalid candidate closure\n";return 5;}
  ofstream o(fn);o<<setprecision(17);
  o<<seed.p.size()<<" "<<best.p.size()<<" "<<calls<<" "<<evals<<" "<<cuts<<" "<<repay<<" "<<open.size()<<"\n";
  for(auto q:best.p)o<<q.x<<" "<<q.y<<" "<<q.t<<"\n";
}
