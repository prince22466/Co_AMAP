#include <bits/stdc++.h>
using namespace std;
struct Tile {double x,y,a;};struct Row{double v,l,h;};struct I{double l,h;};struct State{vector<Tile>p;vector<vector<I>>seg;};
double gap(Tile p,Tile q){double best=-10;for(double a:{p.a,p.a+M_PI/2,q.a,q.a+M_PI/2}){double d=(p.x-q.x)*cos(a)+(p.y-q.y)*sin(a);double h=(abs(cos(p.a-a))+abs(sin(p.a-a))+abs(cos(q.a-a))+abs(sin(q.a-a)))/2;best=max(best,abs(d)-h);}return best;}
struct Fixture{
 double L,th,c,s,P,pad,phase;vector<Row>rows;vector<vector<State>>banks;bool ok[4][14][4][14]{};int config;
 Fixture(double side,double theta,double ph,int cfg,bool relaxed): L(side),th(theta),c(cos(th)),s(sin(th)),P(relaxed?1.0:1.000003),pad(relaxed?-1e-8:1e-6),phase(ph),config(cfg){
 double wall=(abs(c)+abs(s))*.5+pad;
 for(int k=-30;k<=30;k++){double v=(k+ph)*1.000003,lo=-90,hi=90;
  for(auto [coef,off]:vector<pair<double,double>>{{c,-v*s},{s,v*c}}){if(abs(coef)<1e-12){if(abs(off)>L/2-wall){lo=99;hi=-99;}}else{double x=(wall-L/2-off)/coef,y=(L/2-wall-off)/coef;lo=max(lo,min(x,y));hi=min(hi,max(x,y));}}
  if(lo<=hi)rows.push_back({v,lo,hi});}
 }
 I cut(Row r,Tile q){double dx=q.x-L/2,dy=q.y-L/2,u=dx*c+dy*s,v=-dx*s+dy*c;double ca=cos(q.a-th),sa=sin(q.a-th),h=(1+abs(ca)+abs(sa))*.5+pad,dv=r.v-v;
 if(abs(dv)>=h)return{1,0};double l=-h,e=h;
 for(auto [x,y]:vector<pair<double,double>>{{ca,sa},{-sa,ca}}){if(abs(x)<1e-13){if(abs(y*dv)>=h)return{1,0};}else{double a=(-h-y*dv)/x,b=(h-y*dv)/x;l=max(l,min(a,b));e=min(e,max(a,b));}}return{l+u,e+u};}
 State state(vector<Tile> p){State z;z.p=p;z.seg.resize(rows.size());for(int j=0;j<(int)rows.size();j++)for(Tile q:p){I d=cut(rows[j],q);if(d.l<=d.h&&d.h>=rows[j].l&&d.l<=rows[j].h)z.seg[j].push_back(d);}return z;}
 void build(){
 // Adjacent (not opposite) walls. State 0=absent, others=length 1..6 at either root offset. Unequal angles allow mild fanning.
 vector<double>angs=config==0?vector<double>{-.135,-.19,.25,.19}:config==1?vector<double>{.23,.17,-.20,-.26}:vector<double>{-.31,-.23,-.16,-.21};
 vector<double>ports=config==0?vector<double>{3.4,6.5,2.4,5.6}:config==1?vector<double>{2.6,5.4,3.8,6.7}:vector<double>{4.5,7.1,2.0,5.4};
 for(int g=0;g<4;g++){vector<State> bank{state({})};for(int ip=0;ip<2;ip++){double a=angs[g],w=(abs(cos(a))+abs(sin(a)))*.5+3e-6,port=ports[g]+(ip?0.34:-.34);
  vector<Tile> p;for(int j=0;j<6;j++){double x,y;if(g<2){x=w+j*1.000008*cos(a);y=L-port+j*1.000008*sin(a);}else{x=port+j*1.000008*sin(a);y=L-w-j*1.000008*cos(a);}
   if(min({x,y,L-x,L-y})<w-1e-8)break;p.push_back({x,y,a});bank.push_back(state(p));}}
  banks.push_back(bank);}
 for(int i=0;i<4;i++)for(int j=0;j<i;j++)for(int a=0;a<(int)banks[i].size();a++)for(int b=0;b<(int)banks[j].size();b++){bool o=true;for(auto u:banks[i][a].p)for(auto v:banks[j][b].p)if(gap(u,v)<pad)o=false;ok[i][a][j][b]=o;}}
 int evaluate(array<int,4> ix,vector<Tile>*out=nullptr,int*locked=nullptr){
 int cnt=0,base=0;for(int i=0;i<4;i++){cnt+=banks[i][ix[i]].p.size();if(out)for(auto q:banks[i][ix[i]].p)out->push_back(q);}base=cnt;
 for(int j=0;j<(int)rows.size();j++){auto r=rows[j];array<I,40> seg;int n=0;for(int i=0;i<4;i++)for(auto I:banks[i][ix[i]].seg[j])seg[n++]=I;
  sort(seg.begin(),seg.begin()+n,[](auto x,auto y){return x.l<y.l;});
  auto fill=[&](double l,double h){if(l>h)return;int n=1+int(floor((h-l)/P));cnt+=n;if(out)for(int m=0;m<n;m++){double u=l+.5*(h-l-(n-1)*P)+m*P;out->push_back({L*.5+c*u-s*r.v,L*.5+s*u+c*r.v,th});}};
  double cur=r.l;for(int k=0;k<n;k++){if(seg[k].l>cur)fill(cur,min(r.h,seg[k].l));cur=max(cur,seg[k].h);}fill(cur,r.h);
  if(locked){int b=1+int(floor((r.h-r.l)/P));for(int m=0;m<b;m++){double u=r.l+.5*(r.h-r.l-(b-1)*P)+m*P;bool good=true;for(int k=0;k<n;k++)if(seg[k].l<u&&u<seg[k].h)good=false;base+=good;}}
 }if(locked)*locked=base;return cnt;}
 void save(string name,vector<Tile> p){ofstream f(name);f<<"x,y,angle\n"<<setprecision(16);for(auto z:p)f<<z.x<<","<<z.y<<","<<z.a<<"\n";}
 void run(string name){build();int best=-1,tri=-1,lock=-1,triLock=-1,count=0,pairBest=-1,bestActive=-1;array<int,4> bidx{},tidx{};map<int,int>H;
 for(int a=0;a<(int)banks[0].size();a++)for(int b=0;b<(int)banks[1].size();b++){if(!ok[1][b][0][a])continue;
 for(int d=0;d<(int)banks[2].size();d++){if(!ok[2][d][1][b]||!ok[2][d][0][a])continue;
 for(int e=0;e<(int)banks[3].size();e++){if(!ok[3][e][2][d]||!ok[3][e][0][a]||!ok[3][e][1][b])continue;
 array<int,4>x{a,b,d,e};int l=0,n=evaluate(x,nullptr,&l),u=banks[0][a].p.size()+banks[1][b].p.size(),v=banks[2][d].p.size()+banks[3][e].p.size();count++;H[n]++;
 if(n>best||(n==best&&min(u,v)>bestActive)){best=n;bidx=x;bestActive=min(u,v);}lock=max(lock,l);if(min(u,v)>=2){if(n>tri){tri=n;tidx=x;}triLock=max(triLock,l);}else if(u==0||v==0)pairBest=max(pairBest,n);
 }}}vector<Tile>out,tar;evaluate(bidx,&out);evaluate(tidx,&tar);save(name+".csv",out);save(name+"_both.csv",tar);
 cout<<name<<" "<<evaluate({0,0,0,0})<<" "<<count<<" "<<lock<<" "<<pairBest<<" "<<best<<" "<<triLock<<" "<<tri;for(int x:tidx)cout<<" "<<x;cout<<" "<<banks[0][tidx[0]].p.size()+banks[1][tidx[1]].p.size()<<" "<<banks[2][tidx[2]].p.size()+banks[3][tidx[3]].p.size()<<"\n";
 }
};
int main(int argc,char**argv){
 if(argc<2)return 1;
 if(string(argv[1])=="toy"){
 // Match the exact adaptive/locked core on a core rail cut by two genuinely tilted dimers.
 for(double L:{5.97,6.63,7.47})for(int g=0;g<40;g++){
 Fixture F(L,.10,0,0,false);F.rows={{0.,-L/2+.56,L/2-.56}};
 vector<Tile>p={{1.45+.03*g,L/2+.72,-.26},{1.45+.03*g+sin(.26)*1.000008,L/2+.72+cos(.26)*1.000008,-.26}};
 vector<Tile>q={{L-1.6-.015*g,L/2-.70,.21},{L-1.6-.015*g+sin(.21)*1.000008,L/2-.70-cos(.21)*1.000008,.21}};
 bool ok=true;for(auto x:p)for(auto y:q)if(gap(x,y)<1e-6)ok=false;if(!ok)continue;
 F.banks={{F.state(p)},{F.state({})},{F.state(q)},{F.state({})}};int l=0;vector<Tile>o;int n=F.evaluate({0,0,0,0},&o,&l);if(n>=l+1&&n>=7){cout<<"toy "<<L<<" "<<g<<" "<<l<<" "<<n<<"\n";F.save("toy.csv",o);return 0;}}
 return 2;}
 for(int c=0;c<3;c++)for(int r=0;r<2;r++){Fixture f(17.995,.12599095537834065,0.,c,r);f.run(string(r?"outer":"strict")+to_string(c));}
return 0;
}
