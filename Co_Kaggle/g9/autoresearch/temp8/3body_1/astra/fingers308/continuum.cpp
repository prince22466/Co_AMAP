#define main discrete_main
#include "fingers.cpp"
#undef main
struct CState{int k;vector<Tile>lo,hi;vector<vector<pair<long long,long long>>> obs;};
struct CD{
 Fixture f;int ndiv;vector<vector<CState>> banks;vector<vector<vector<vector<bool>>>> ok;
 double guard; const long long sc=100000000;vector<pair<long long,long long>> radi;
 CD(int cfg,int nd,double g):f(17.995,.12599095537834065,0.,cfg,true),ndiv(nd),guard(g){ f.pad=-g;
 for(auto r:f.rows)radi.push_back({(long long)floor((r.l-guard)*sc),(long long)ceil((r.h+guard)*sc)});}
 void build(){
 vector<double>angs=f.config==0?vector<double>{-.135,-.19,.25,.19}:f.config==1?vector<double>{.23,.17,-.20,-.26}:vector<double>{-.31,-.23,-.16,-.21};
 vector<double>ports=f.config==0?vector<double>{3.4,6.5,2.4,5.6}:f.config==1?vector<double>{2.6,5.4,3.8,6.7}:vector<double>{4.5,7.1,2.0,5.4};
 for(int g=0;g<4;g++){vector<CState> bank;CState zero;zero.k=0;zero.obs.resize(f.rows.size());bank.push_back(zero);
  auto tile=[&](double ph,int j){double a=angs[g],w=(abs(cos(a))+abs(sin(a)))*.5+3e-6,port=ports[g]+ph;
  if(g<2)return Tile{w+j*1.000008*cos(a),f.L-port+j*1.000008*sin(a),a};
  return Tile{port+j*1.000008*sin(a),f.L-w-j*1.000008*cos(a),a};};
  for(int m=0;m<ndiv;m++){CState st=zero;for(int k=0;k<6;k++){
   auto l=tile(-.34+.68*m/ndiv,k),h=tile(-.34+.68*(m+1)/ndiv,k);
   // Ignore wall containment for a conservative upper (only broadens).
   st.k++;st.lo.push_back(l);st.hi.push_back(h);
   for(int j=0;j<(int)f.rows.size();j++){I a=f.cut(f.rows[j],l),b=f.cut(f.rows[j],h);double x=max(a.l,b.l),y=min(a.h,b.h);
   if(x<y){auto lx=(long long)ceil((x+guard)*sc),ry=(long long)floor((y-guard)*sc);
   if(lx<ry&&lx<=radi[j].second&&ry>=radi[j].first)st.obs[j].push_back({lx,ry});}}
   bank.push_back(st);}}
  banks.push_back(bank);}
 ok.resize(4);for(int i=0;i<4;i++){ok[i].resize(i);for(int j=0;j<i;j++){ok[i][j].assign(banks[i].size(),vector<bool>(banks[j].size(),true));
 for(int a=0;a<(int)banks[i].size();a++)for(int b=0;b<(int)banks[j].size();b++){
 auto &u=banks[i][a],&v=banks[j][b];
 for(int k=0;k<u.k;k++)for(int m=0;m<v.k;m++){
 bool all=true;for(auto aa:{u.lo[k],u.hi[k]})for(auto bb:{v.lo[m],v.hi[m]})if(hypot(aa.x-bb.x,aa.y-bb.y)>1.-3*guard)all=false;
 if(all)ok[i][j][a][b]=false;}}}}
 }
 void run(){build();int best=-1,both=-1;long n=0;array<int,4>bid{};
 for(int a=0;a<(int)banks[0].size();a++)for(int b=0;b<(int)banks[1].size();b++){if(!ok[1][0][b][a])continue;
 for(int d=0;d<(int)banks[2].size();d++){if(!ok[2][1][d][b]||!ok[2][0][d][a])continue;
 for(int e=0;e<(int)banks[3].size();e++){if(!ok[3][2][e][d]||!ok[3][0][e][a]||!ok[3][1][e][b])continue;
 array<int,4>x{a,b,d,e};int b01=banks[0][a].k+banks[1][b].k,b23=banks[2][d].k+banks[3][e].k;int total=b01+b23;n++;
 for(int j=0;j<(int)radi.size();j++){pair<long long,long long> seg[32];int ns=0;for(int i=0;i<4;i++)
  for(auto it:banks[i][x[i]].obs[j])seg[ns++]=it;sort(seg,seg+ns); auto [l,h]=radi[j];auto cur=l;
  auto val=[&](long long s,long long t){return t<s?0:int(1+(t-s)/sc);};
  for(int k=0;k<ns;k++){if(seg[k].first>=cur)total+=val(cur,min(h,seg[k].first));cur=max(cur,seg[k].second);}
  if(ns==0||cur<=h)total+=val(cur,h);
 }if(total>best){best=total;bid=x;}if(min(b01,b23)>=2)both=max(both,total);
 }}}
 cout<<f.config<<" "<<ndiv<<" "<<n<<" "<<best<<" "<<both;for(auto v:bid)cout<<" "<<v;cout<<"\n";
 }
};
int main(int argc,char**argv){int n=argc>1?atoi(argv[1]):3;for(int i=0;i<3;i++){CD f(i,n,argc>2?atof(argv[2]):1e-8);f.run();}}
