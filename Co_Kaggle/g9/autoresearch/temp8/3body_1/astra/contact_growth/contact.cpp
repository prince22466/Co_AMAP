#include <bits/stdc++.h>
using namespace std;
// Center-space contact construction; solve for each new center at intersections of generated exclusion faces.
struct V{double x,y;V operator+(V v)const{return {x+v.x,y+v.y};}V operator-(V v)const{return {x-v.x,y-v.y};}V operator*(double a)const{return{x*a,y*a};}};
double dot(V a,V b){return a.x*b.x+a.y*b.y;}double cr(V a,V b){return a.x*b.y-a.y*b.x;}
struct T{V p;int a;};struct H{vector<V>h;vector<pair<V,double>> axes;};struct Site{V p;int a;};
vector<V> hull(vector<V> p){sort(p.begin(),p.end(),[](auto a,auto b){return a.x<b.x||(a.x==b.x&&a.y<b.y);});vector<V> h(40);int k=0;
 for(auto v:p){while(k>1&&cr(h[k-1]-h[k-2],v-h[k-1])<=1e-12)--k;h[k++]=v;}int threshold=k+1;
 for(int i=p.size()-2;i>=0;--i){V v=p[i];while(k>=threshold&&cr(h[k-1]-h[k-2],v-h[k-1])<=1e-12)--k;h[k++]=v;}h.resize(k-1);return h;}
bool hit(V a,V b,V p,V q,V &v){V d=b-a,e=q-p;double z=cr(d,e);if(abs(z)<1e-12)return false;double t=cr(p-a,e)/z,u=cr(p-a,d)/z;if(t< -1e-9||t>1+1e-9||u< -1e-9||u>1+1e-9)return false;v=a+d*t;return true;}
struct G{
 double L,half=0.50000015,edge=1e-7;vector<double>a,w;vector<V>ex,ey;vector<vector<H>>Hc;vector<T>p;
 using Key=pair<long long,long long>;vector<map<Key,V>> sites;vector<vector<V>>walls;int counter=0;
 G(double l,vector<double>angs):L(l),a(angs){int K=a.size();sites.resize(K);Hc.resize(K,vector<H>(K));walls.resize(K);
   for(auto z:a){ex.push_back({cos(z),sin(z)});ey.push_back({-sin(z),cos(z)});w.push_back(half*(abs(cos(z))+abs(sin(z)))+edge);}
   for(int i=0;i<K;i++){double lo=w[i],hi=L-lo;walls[i]={{lo,lo},{hi,lo},{hi,hi},{lo,hi}};
   for(int j=0;j<K;j++){vector<V> corners;for(int e:{-1,1})for(int f:{-1,1})for(int g:{-1,1})for(int h:{-1,1}){
      corners.push_back((ex[i]*e+ey[i]*f+ex[j]*g+ey[j]*h)*half);}
    auto &B=Hc[i][j];B.h=hull(corners);
    for(auto u:vector<V>{ex[i],ey[i],ex[j],ey[j]})B.axes.push_back({u,half*(abs(dot(u,ex[i]))+abs(dot(u,ey[i]))+abs(dot(u,ex[j]))+abs(dot(u,ey[j])))});
   }for(auto v:walls[i])put(i,v);}
 }
 double gap(int a1,V d,int a2)const{double g=-1e30;for(auto [u,b]:Hc[a1][a2].axes)g=max(g,abs(dot(d,u))-b);return g;}
 bool legal(int k,V v)const{if(min({v.x-w[k],v.y-w[k],L-w[k]-v.x,L-w[k]-v.y}) < -3e-8)return false;
   for(auto t:p){V d=v-t.p;if(max(abs(d.x),abs(d.y))>1.417)continue;if(gap(k,d,t.a)< -3e-8)return false;}return true;}
 void put(int k,V v){if(legal(k,v))sites[k][{llround(v.x*1e7),llround(v.y*1e7)}]=v;}
 void add(T t){if(!legal(t.a,t.p))throw runtime_error("invalid inserted site");p.push_back(t);int ix=p.size()-1;
   for(int k=0;k<(int)a.size();k++){
    // Inserting a tile can only remove old pockets; the new contacts have to involve that tile.
    auto &S=sites[k];for(auto it=S.begin();it!=S.end();){V d=it->second-t.p;
        if(max(abs(d.x),abs(d.y))<=1.417&&gap(k,d,t.a)<-3e-8)it=S.erase(it);else ++it;}
    auto &h=Hc[k][t.a].h;for(auto u:h)put(k,t.p+u);
    for(int e=0;e<(int)h.size();e++){V u=t.p+h[e],v=t.p+h[(e+1)%h.size()],z;
       for(int f=0;f<4;f++)if(hit(u,v,walls[k][f],walls[k][(f+1)%4],z))put(k,z);
       for(int i=0;i<ix;i++){T old=p[i];V d=t.p-old.p;if(dot(d,d)>8.00001)continue;auto &g=Hc[k][old.a].h;
         for(int f=0;f<(int)g.size();f++)if(hit(u,v,old.p+g[f],old.p+g[(f+1)%g.size()],z))put(k,z);
       }
    }
   }
 }
 double rank(int k,V v,int mode)const{
   int walls=0,ct=0,mix=0;double len=0,near=0; V mid={L*.5,L*.5};
   for(double d:{v.x-w[k],v.y-w[k],L-v.x-w[k],L-v.y-w[k]}){if(abs(d)<2e-6)walls++;else if(d<1)near+=(1-d)*.3;}
   for(auto t:p){V d=v-t.p;if(max(abs(d.x),abs(d.y))>2.25)continue;double g=gap(k,d,t.a);
     if(abs(g)<2e-6){ct++;if(t.a!=k)mix++;else {double x=abs(dot(d,ex[k])),y=abs(dot(d,ey[k]));len+=max(0.,2*half-min(x,y));}}
     else if(g<.65)near+=1.-g/.65;
   }
   double dx=abs(v.x-mid.x),dy=abs(v.y-mid.y);double radius=max(dx,dy),depth=min({v.x,v.y,L-v.x,L-v.y});
   long long hv=llround(v.x*72727)+llround(v.y*91613)*37+1009*k+2591*mode;unsigned z=(unsigned)hv*2654435761U;z^=z>>13;double noise=double(z&65535)/65535.;
   // Four preregistered priorities. Contacts are planar geometry, not an angle sweep.
   switch(mode%4){
    case 0:return 3*(ct+walls)+.95*len+.75*mix+.13*near-.28*depth-.035*(v.y+v.x)+.09*noise;
    case 1:return 2.8*(ct+walls)+.22*len+1.35*mix+.18*near-.12*radius-.06*(v.y+.3*v.x)+.09*noise;
    case 2:return (ct+walls)+.6*len+.3*mix+.1*near-1.6*v.y-.15*v.x+.03*noise;
    default:return 2.5*ct+3.1*walls+1.55*len+.38*mix+.07*near-.5*depth-.03*(v.y+v.x)+.07*noise;
   }
 }
 bool next(int mode){bool have=false;T best{};double r=-1e99;
   for(int k=0;k<(int)a.size();k++)for(auto [key,v]:sites[k]){double z=rank(k,v,mode);if(z>r){r=z;best={v,k};have=true;}}
   if(have){add(best);}
   return have;}
 void out(string base){ofstream f(base+".csv");f<<"x,y,angle\n"<<setprecision(17);vector<int>N(a.size());int mixed=0;
   for(int i=0;i<(int)p.size();i++){auto t=p[i];f<<t.p.x<<","<<t.p.y<<","<<a[t.a]<<"\n";N[t.a]++;for(int j=0;j<i;j++)if(p[j].a!=t.a&&abs(gap(t.a,t.p-p[j].p,p[j].a))<2e-6)mixed++;}
   cout<<base<<" count "<<p.size()<<" phase";for(int n:N)cout<<" "<<n;cout<<" cross_contacts "<<mixed<<" remaining "<<accumulate(sites.begin(),sites.end(),0,[](int s,auto &m){return s+(int)m.size();})<<"\n";
 }
};
int main(int argc,char**argv){
 if(argc<3){cerr<<"usage: contact pocket OUT | contact run OUT RANK SEEDCLASS\n";return 2;}
 string job=argv[1],prefix=argv[2];
 if(job=="pocket"){
   // Four corner seeds; central square deliberately not supplied. Only its bearing is offered.
   double L=2+sqrt(.5)+2e-6;G g(L,{0,M_PI/4});for(auto pt:g.walls[0])g.add({pt,0});g.next(0);g.out(prefix);return 0;
 }
 if(job=="run"){
   if(argc!=5)return 2;
   int mode=atoi(argv[3]),seed=atoi(argv[4]);
   if(mode<0||mode>3||seed<0||seed>2){return 2;}
   double L=13.992;vector<double> ang=seed==0?vector<double>{0}:vector<double>{0,M_PI/4,atan(1./7),-atan(1./7)};
   G g(L,ang);if(seed==2){V c={L*.5,L*.5};g.add({c,1});double d=.5+sqrt(.5)/2+4e-7;for(int x:{-1,1})for(int y:{-1,1})g.add({c+V{x*d,y*d},0});}
   while(g.p.size()<220&&g.next(mode)){}g.out(prefix);return 0;
 }
}
