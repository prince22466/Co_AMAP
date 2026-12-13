// Equal-query hard-square event relays (and stop/restart comparator).
#define main pressure_main_unused
#include "pressure_replica.cpp"
#undef main
constexpr double GUARD=2.5e-8;


struct Dir{double x,y;};
XY geom(Pose a){double u=cos(a.t),v=sin(a.t);return {a.x,a.y,u,v,.5*(fabs(u)+fabs(v))};}
array<Dir,4> axes(XY a,XY b){return {Dir{a.c,a.s},Dir{-a.s,a.c},Dir{b.c,b.s},Dir{-b.s,b.c}};}
double dot(Dir a,Dir b){return a.x*b.x+a.y*b.y;}
double support(double C,double S){return .5*(1+fabs(C)+fabs(S));}
double sup(XY a,XY b){return support(a.c*b.c+a.s*b.s,a.c*b.s-a.s*b.c);}
double inf=1e30;
constexpr double PAD=8e-8;
bool gapok(XY a,XY b){
  return gap(a,b)>=PAD*.8;
}
bool legal(const vector<Pose>&q,double L){
  vector<XY> a;for(auto p:q)a.push_back(geom(p));
  for(size_t i=0;i<a.size();i++){
    auto p=a[i];if(min(min(p.x,p.y),min(L-p.x,L-p.y))<p.wall+PAD*.7)return false;
    for(size_t j=0;j<i;j++)if(!gapok(p,a[j]))return false;
  }
  return true;
}
pair<double,int> first(const vector<Pose>&q,int i,Dir v,double L,double max_distance){
  XY a=geom(q[i]);double amount=max_distance;int k=-1;
  double h=a.wall+PAD;
  for(int s=0;s<2;s++){
    double d=s?v.y:v.x,x=s?a.y:a.x;
    if(fabs(d)<1e-14) continue;
    double m=(d>0?(L-h-x)/d:(h-x)/d);
    if(m<amount){amount=max(0.,m);k=-2;}
  }
  for(int j=0;j<(int)q.size();j++)if(i!=j){
    XY b=geom(q[j]);
    Dir delta{b.x-a.x,b.y-a.y};
    if(dot(delta,delta)>sq(amount+1.415))continue;
    auto u=axes(a,b);double h=sup(a,b)+PAD, lo=-inf,hi=inf;
    for(Dir axis:u){
      double p=dot(delta,axis),s=dot(v,axis);
      if(fabs(s)<1e-14){if(fabs(p)>=h){lo=inf;break;}continue;}
      double l=(p-h)/s,r=(p+h)/s;
      if(l>r)std::swap(l,r);
      lo=max(lo,l);hi=min(hi,r);
      if(hi<=lo)break;
    }
    if(hi>max(lo,0.)+1e-12 && lo<amount){amount=max(0.,lo);k=j;}
  }
  return {amount,k};
}
bool rotate(vector<Pose>&q,int i,double d,double L){
  // Keep the hard endpoint legal and sample two interior angles as a guard.
  for(double s:{.33333333333333,.66666666666667,1.}){
    auto p=q[i];p.t+=s*d;auto a=geom(p);
    if(min(min(a.x,a.y),min(L-a.x,L-a.y))<a.wall+PAD)return false;
    for(int j=0;j<(int)q.size();j++)if(i!=j)if(!gapok(a,geom(q[j])))return false;
  }
  q[i].t=wrap(q[i].t+d);return true;
}
pair<double,array<double,2>> actual(const vector<Pose>&q){
  double left=inf,right=-inf,top=-inf,bot=inf;
  for(auto p:q){
    auto a=geom(p);
    left=min(left,a.x-a.wall);right=max(right,a.x+a.wall);
    bot =min(bot, a.y-a.wall);top=max(top,a.y+a.wall);
  }
  return {max(right-left,top-bot)+2*PAD, {(.5*(left+right)),(.5*(top+bot))}};
}
double contract(vector<Pose>& q){
  double u=0.;
  for(int i=0;i<(int)q.size();i++)for(int j=0;j<i;j++){
    XY a=geom(q[i]),b=geom(q[j]);
    Dir d{b.x-a.x,b.y-a.y};
    auto U=axes(a,b);double m=0.;
    for(auto v:U)m=max(m,fabs(dot(d,v)));
    u=max(u,(sup(a,b)+1.2*PAD)/m);
  }
  auto [L,c]=actual(q);
  u=min(1.,u);
  for(auto &p:q){p.x=c[0]+u*(p.x-c[0]);p.y=c[1]+u*(p.y-c[1]);}
  auto [Ln,b]=actual(q);
  for(auto &p:q){p.x+=.5*Ln-b[0];p.y+=.5*Ln-b[1];}
  return Ln;
}
void expand(vector<Pose>&q,double A,double L,double f){
  double s=1.+f*(L/A-1.);
  for(auto&p:q){p.x=(p.x-A*.5)*s+L*.5;p.y=(p.y-A*.5)*s+L*.5;}
}
vector<Pose> original(int family,RNG&r){
  const double S=1.+4e-7;
  vector<Pose> p;
  if(family==0){
    vector<int> idx; for(int i=0;i<36;i++)idx.push_back(i);shuffle(idx.begin(),idx.end(),r);
    for(int k=0;k<26;k++){int i=idx[k];p.push_back({S*(i%6+.5),S*(i/6+.5),0});}
  }else{
    double L=(2.+sqrt(.5))*S;
    for(double x:{S*.5,L-S*.5})for(double y:{S*.5,L-S*.5})p.push_back({x,y,0.});
    p.push_back({L*.5,L*.5,PI/4});
    for(int row=0;row<5;row++)for(int col=0;col<5;col++)if(row>=2||col>=2){
      double x=col<2?S*(col+.5):L+(col-1.5)*S;
      double y=row<2?S*(row+.5):L+(row-1.5)*S;
      p.push_back({x,y,0});
    }
  }
  auto [L,c]=actual(p);
  for(auto&q:p){q.x+=.5*L-c[0];q.y+=.5*L-c[1];}
  int turns=(int)(uni(r)*4.);bool mirror=uni(r)<.5;
  for(int j=0;j<turns;j++)for(auto&q:p){double x=q.x;q.x=L-q.y;q.y=x;q.t=wrap(q.t+PI*.5);}
  if(mirror)for(auto&q:p){q.x=L-q.x;q.t=wrap(PI-q.t);}
  return p;
}
int main(int argc,char**argv){
  if(argc!=5)return 2;
  int trial=stoi(argv[1]),relays=stoi(argv[2]),nphase=stoi(argv[3]);string out=argv[4];
  RNG rr(13852071+77931*trial);
  auto q=original(trial%2,rr);
  double L=actual(q).first;
  if(q.size()!=26 ||!legal(q,L)){cerr<<q.size()<<" source illegal at "<<L<<"\n";return 4;}
  ofstream o(out);o<<setprecision(17);
  auto save=[&](int ph, double L,int calls,int hit,int rel,int rotate_ok, double traveled,int retry){
    o<<ph<<" "<<L<<" "<<calls<<" "<<hit<<" "<<rel<<" "<<rotate_ok<<" "<<traveled<<" "<<retry<<"\n";
    for(auto p:q)o<<p.x<<" "<<p.y<<" "<<p.t<<"\n";
  };
  save(-1,L,0,0,0,0,0.,0);
  vector<Pose> best=q;double bestL=L;
  for(int phase=0;phase<nphase;phase++){
    if(phase%5==4){q=best;L=bestL;}
    double W=L+array<double,8>{.057,.115,.230,.070,.145,.045,.095,.15}[phase%8];
    expand(q,L,W,.58);L=W;
    int carry=-1,retry=0;Dir direction={0,0};
    double left=0.;int hops=0;double sum=0.;
    int calls=0,hits=0,passed=0,turns=0;
    for(int s=0;s<1700;s++){
      int spinning=(int)(uni(rr)*q.size());
      double spin=(.051+.048*(phase%3))*gaussian(rr);
      if(s%2==0 && rotate(q,spinning,spin,L))turns++;
      // Draw the same fresh-start opportunities even during an existing relay.
      int start=(int)(uni(rr)*q.size());
      int side=(int)(uni(rr)*4);
      double t=uni(rr)*2*PI;
      double devi=gaussian(rr)*.14;
      double length=.40+uni(rr)*.95;
      if(carry<0||left<1e-7||hops>14){
        if(s%3==0){
          double lo=inf;
          for(int k=0;k<(int)q.size();k++){
            auto a=geom(q[k]);double b= side==0?a.x:side==1?L-a.x:side==2?a.y:L-a.y;
            b-=a.wall;if(b<lo){lo=b;start=k;}
          }
          t=array<double,4>{0,PI,PI*.5,-PI*.5}[side]+devi;
        }
        carry=start;direction={cos(t),sin(t)};left=length;hops=0;retry++;
      }
      auto [f,k]=first(q,carry,direction,L,left);
      double mov=max(0.,f-GUARD);
      q[carry].x+=mov*direction.x;q[carry].y+=mov*direction.y;
      calls++;sum+=mov;left-=max(f,0.);
      if(k>=0){hits++;if(relays){passed++;carry=k;hops++;}else carry=-1;}
      else carry=-1;
    }
    if(!legal(q,L)){cerr<<"illegal hard phase "<<phase<<"\n";return 5;}
    L=contract(q);
    if(!legal(q,L)){cerr<<"illegal hard squeeze "<<phase<<"\n";return 6;}
    if(L<bestL){best=q;bestL=L;}
    save(phase,L,calls,hits,passed,turns,sum,retry);
  }
}
