#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
using namespace std; using I=long long; using B=__int128_t;
constexpr I S=1000000,H=6881950,T=4096,RD=707100, RDISK=499990,JIT=1;
I fl(I a,I b){assert(b>0);return a>=0?a/b:-((-a+b-1)/b);} I ce(I a,I b){return -fl(-a,b);}
I iroot(B a){I r=sqrtl((long double)a);while(B(r+1)*(r+1)<=a)++r;while(B(r)*r>a)--r;return r;}
struct Interval{I lo,hi,z;int label;};
struct Cell{int x0,x1,y0,y1,t0,t1;};
struct Group{int x0=9999999,x1=-9999999,y0=9999999,y1=-9999999;int mask=0;bool live=false;};
vector<I> centers;vector<Interval> fr[2];
int rem[5]; // wall, inner collision (or disk), excessive deficit, geometry numeric not used, kept.
int classify(Cell w){
 const I amin=(w.t0<=0 && w.t1>=0)?0:min(abs(w.t0),abs(w.t1)),amx=max(abs(w.t0),abs(w.t1));
 // lower bound on 0.5*S*(T+amin)/sqrt(T*T+amin*amin). Using ceil sqrt of denominator is safe.
 I nd=T*T+amin*amin,sn=iroot(nd);bool sq=sn*sn==nd;I bound=H-(S*(T+amin)/(2*(sn+!sq)));
 w.x0=max<I>(w.x0,-bound);w.x1=min<I>(w.x1,bound);w.y0=max<I>(w.y0,-bound);w.y1=min<I>(w.y1,bound);
 if(w.x1<w.x0||w.y1<w.y0){rem[0]++;return -1;}
 const I x=(w.x0+w.x1)/2,y=(w.y0+w.y1)/2,hx=max(x-w.x0,w.x1-x),hy=max(y-w.y0,w.y1-y),p=(w.t0+w.t1)/2,dp=max(p-w.t0,w.t1-p);
 I ss=iroot(B(S/2)*(S/2)*nd);
 // Guaranteed fixed inner square; face normals (T,p),(-p,T) are deliberately unnormalized.
 // Bound changes of slope using |xrel|,|yrel| <= radius .708 within the nominal proxy.
 I C=ss-max(T*hx+amx*hy,T*hy+amx*hx)-708000*dp-(T+amx)*JIT-2;
 assert(C>0);
 const I denom=T*T+p*p,ab=abs(p); assert(B(2)*C*C<B(708000)*708000*denom); // proxy circumradius < .708
 // Guaranteed overlap with any source rational diamond; on {x+y,x-y} support is 2TC/denom, on {T,p} support is RD*T+C.
 for(I a:centers){
  I X=x-a,Y=y-a;if(abs(X)>1450000||abs(Y)>1450000)continue;
  if((max(abs(X+Y),abs(X-Y))-RD)*denom<2*T*C && max(abs(T*X+p*Y),abs(-p*X+T*Y))<C+RD*T){rem[1]++;return -1;}
 }
 int signature=0;
 for(int f=0;f<4;f++){
  // phases H(.77),V(.77),H(.99),V(.99).
  I X=f%2?y:x,Y=f%2?x:y,P=f%2?-p:p;
  int hit=0;
  for(auto q:fr[f/2]){
   if(abs(q.z-Y)*denom>=C*(T+ab))continue;
   I dy=q.z-Y,l=ce(-C-P*dy,T),r=fl(C-P*dy,T);
   if(P>0){l=max(l,ce(T*dy-C,P));r=min(r,fl(T*dy+C,P));}
   else if(P<0){l=max(l,ce(-T*dy-C,-P));r=min(r,fl(-T*dy+C,-P));}
   else if(abs(T*dy)>=C)continue;
   l+=X+1;r+=X-1;
   if(l>=r||l>=q.hi||r<=q.lo)continue;
   I deficit=(q.hi-q.lo)/S-max<I>(0,l-q.lo)/S-max<I>(0,q.hi-r)/S;
   if(deficit>1||(deficit==1&&hit)){rem[2]++;return -1;}
   if(deficit==1)hit=q.label;
  }
  signature|=hit<<(5*f);
 }
 rem[4]++;return signature;
}
bool compat(int i,int j){for(int f=0;f<4;f++,i>>=5,j>>=5)if((i&31)&&(j&31)&&(i&31)!=(j&31))return false;return true;}
I maxd2(int x0,int x1,int y0,int y1,const Group&z){I dx=max(abs(x0-z.x1),abs(x1-z.x0)),dy=max(abs(y0-z.y1),abs(y1-z.y0));return dx*dx+dy*dy;}
int main(int argc,char**argv){
 for(int i=0;i<16;i++){I a;if(!(cin>>a))return 2;centers.push_back(a);}
 for(int f=0;f<2;f++){int n;cin>>n;I cap=0;for(int j=1;j<=n;j++){Interval a;cin>>a.lo>>a.hi>>a.z;a.label=j;cap+=(a.hi-a.lo)/S;fr[f].push_back(a);}assert(cap==158&&n<=31);}
 int maxlev=argc>1?atoi(argv[1]):5;
 vector<Cell> cells;
 for(int x=-6400000;x<6400000;x+=100000)for(int y=-6400000;y<6400000;y+=100000)for(int t=-T;t<T;t+=256)cells.push_back({x,x+100000,y,y+100000,t,t+256});
 long long total=0;
 for(int lev=0;lev<=maxlev;lev++){
  if(cells.size()>18000000){cout<<"STOP cell budget "<<cells.size()<<endl;return 0;}
  total+=cells.size();fill(rem,rem+5,0);vector<int> keys;keys.reserve(cells.size());map<int,Group> gs;
  for(auto w:cells){int k=classify(w);keys.push_back(k);if(k<0)continue;auto&b=gs[k];b.x0=min(b.x0,w.x0);b.x1=max(b.x1,w.x1);b.y0=min(b.y0,w.y0);b.y1=max(b.y1,w.y1);b.mask=k;}
  map<int,vector<int>> mates;I nm=0,nnear=0,maxclosed=0;
  for(auto i=gs.begin();i!=gs.end();++i)for(auto j=i;j!=gs.end();++j){if(!compat(i->first,j->first))continue;auto&a=i->second;auto&b=j->second;I dd=maxd2(a.x0,a.x1,a.y0,a.y1,b);if(dd<S*S){maxclosed=max(maxclosed,dd);nnear++;continue;}mates[i->first].push_back(j->first);if(i!=j)mates[j->first].push_back(i->first);nm++;}
  vector<Cell> next;I count=0;int mosttilt=0;array<long long,8> angbins{};
  for(size_t n=0;n<cells.size();n++){int k=keys[n];if(k<0||!mates.count(k))continue;auto w=cells[n];bool ok=false;
   for(int j:mates[k]){if(maxd2(w.x0,w.x1,w.y0,w.y1,gs[j])>=S*S){ok=true;break;}}
   if(!ok) continue;
   count++;mosttilt=max(mosttilt,max(abs(w.t0),abs(w.t1)));angbins[min(7,max(abs(w.t0),abs(w.t1))*8/(int)T)]++;
   if(lev==maxlev)continue;
   int xm=(w.x0+w.x1)/2,ym=(w.y0+w.y1)/2,tm=(w.t0+w.t1)/2;
   for(int i=0;i<8;i++)next.push_back({(i&1)?xm:w.x0,(i&1)?w.x1:xm,(i&2)?ym:w.y0,(i&2)?w.y1:ym,(i&4)?tm:w.t0,(i&4)?w.t1:tm});
  }
  cout<<"level "<<lev<<" covered "<<cells.size()<<" wall "<<rem[0]<<" fixed "<<rem[1]<<" deficit "<<rem[2]<<" single_survivors "<<rem[4]<<" signatures "<<gs.size()<<" compatible_near_groups "<<nnear<<" max_near_distance_squared "<<maxclosed<<" unresolved_group_pairs "<<nm<<" retained_cells "<<count<<" max_abs_slope_numerator "<<mosttilt<<" slopebins";for(auto a:angbins)cout<<" "<<a;cout<<endl;
  if(!count){cout<<"CERTIFIED NO PAIR; total visited cells "<<total<<endl;return 0;}cells.swap(next);
 }
 cout<<"STOP level budget; unresolved only, no no-pair claim"<<endl;
}
