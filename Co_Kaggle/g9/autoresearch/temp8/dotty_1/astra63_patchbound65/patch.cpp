#include <algorithm>
#include <vector>
#include <numeric>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>
using namespace std;
constexpr int M=1000000,W=4265267;
constexpr int guard=500, spin=500;
int a[8]={5,0,4,-3,4,3,1,-1};
int b[8]={0,5,3,4,-3,4,1,1};
int threshold[4][4][8];
void init(){
 for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<8;k++){
  long long sum=0;
  for(int z:{i,j})for(int l=2*z;l<2*z+2;l++){
    sum+=1LL*abs(a[k]*a[l]+b[k]*b[l])*(z==3?707106:200000);
  }
  threshold[i][j][k]=sum*(M-spin)/(2*M);
 }
}
struct Box{
 int t,lo[8],hi[8];
 Box(int type,int x,int X,int y,int Y):t(type){
   for(int k=0;k<8;k++){
     lo[k]=min(x*a[k],X*a[k])+min(y*b[k],Y*b[k]);
     hi[k]=max(x*a[k],X*a[k])+max(y*b[k],Y*b[k]);
   }
 }
 Box()=default;
 bool tighten(){
   for(int k=2;k<8;k++){
     // each a[k]x+b[k]y lower/upper gives x,y lower/upper bounds via other side.
     int l=lo[k],h=hi[k];
     for(int d=0;d<2;d++){
       int z=d?b[k]:a[k],w=d?a[k]:b[k];
       int p=l*5-max(lo[1-d]*w,hi[1-d]*w),q=h*5-min(lo[1-d]*w,hi[1-d]*w);
       if(z<0){swap(p,q);p=-p;q=-q;z=-z;}
       lo[d]=max(lo[d],(p-z+1)/z);hi[d]=min(hi[d],(q+z-1)/z);
       if(lo[d]>hi[d])return false;
     }
   }
   for(int k=2;k<8;k++){
     int l=min(lo[0]*a[k],hi[0]*a[k])+min(lo[1]*b[k],hi[1]*b[k]);
     int h=max(lo[0]*a[k],hi[0]*a[k])+max(lo[1]*b[k],hi[1]*b[k]);
     lo[k]=max(lo[k],(l-4)/5);hi[k]=min(hi[k],(h+4)/5);
     if(lo[k]>hi[k])return false;
   }
   return true;
 }
};
int mode(const Box &p,const Box &q){
 int u=-1;
 for(int z=0;z<2;z++){
   int r=z?q.t:p.t;
   if(z && p.t==q.t)break;
   for(int k=2*r;k<2*r+2;k++){
     int h=threshold[p.t][q.t][k];
     if(p.hi[k]-q.lo[k]>=h){
       if(u!=-1)return -2;
       u=k;
     }
     if(q.hi[k]-p.lo[k]>=h){
       if(u!=-1)return -2;
       u=8+k;
     }
   }
 }
 return u;
}
bool ok(const Box &p,const Box &q){
 for(int z:{p.t,q.t})for(int k=2*z;k<2*z+2;k++){
    if(max(p.hi[k]-q.lo[k],q.hi[k]-p.lo[k])>=threshold[p.t][q.t][k])return true;
 }
 return false;
}
bool prop(Box &p,Box &q,bool touch=true){
 int u=mode(p,q);
 if(u==-1)return false;
 if(u==-2)return true;
 int k=u%8,h=threshold[p.t][q.t][k];
 if(u<8){p.lo[k]=max(p.lo[k],q.lo[k]+h);if(touch)q.hi[k]=min(q.hi[k],p.hi[k]-h);}
 else {p.hi[k]=min(p.hi[k],q.hi[k]-h);if(touch)q.lo[k]=max(q.lo[k],p.lo[k]+h);}
 return true;
}
vector<Box> fixeds,live;
void pin(int x,int y,int t,int gx,int gy){
 fixeds.emplace_back(t,x-gx,x+gx,y-gy,y+gy);
}
void turn(int x,int y,int t,int gx,int gy,int r){
 while(r-->0){int h=x;x=-y;y=h;swap(gx,gy);}
 pin(x,y,t,gx,gy);
}
int sign1, sign2;
void hand(int x,int y,int X,int Y,int g,int i,int sign){
 if(sign==1)turn((x+X)/2,(y+Y)/2,1,(X-x)/2+g,(Y-y)/2+g,i);
 else turn((y+Y)/2,(x+X)/2,2,(Y-y)/2+g,(X-x)/2+g,i);
}
void arm(int i,int dl,int dh,int tl,int th){
 int sign=i==0?sign1:sign2;
 if(sign==-1){swap(dl,dh);dl=-dl;dh=-dh;}
 auto rad=[](int d){return min(1507107,(10656854-d)/7);};
 int x=(rad(dl)+dl)/2,X=(rad(dh)+dh)/2,y=(rad(dh)-dh)/2,Y=(rad(dl)-dl)/2;
 int g=guard+5;
 hand(x,y,X,Y,g,i,sign);
 x+=800000-3*th/5;X+=800000-3*tl/5;
 y+=600000+4*tl/5;Y+=600000+4*th/5;
 hand(x,y,X,Y,g,i,sign);
}
void setup(int m,int d,int t,int e,int f,int h,int g){
 fixeds.clear();live.clear();
 pin(0,0,3,guard,guard);
 for(int i=0;i<4;i++)for(int j=0;j<3;j++)for(int k=0;k+j<3;k++)turn(W-M/2-j*M,W-M/2-k*M,0,guard,guard,i);
 arm(0,d-e,d+e,t-f,t+f);
 arm(3,h-e,h+e,g-f,g+f);
 for(int k=0;k<3;k++){
   int H=W-(M-spin)*(k?7:5)/10;
   for(int i=0;i<H;i+=m)for(int j=-4*M;j<H;j+=m){
     if(j+m< -H||j>i+m||j+m< -i-m)continue;
     Box p(k,i,min(i+m,H),max(j,-H),min(j+m,H));
     p.lo[6]=max(0,p.lo[6]);p.hi[7]=min(0,p.hi[7]);
     bool q=true;
     for(int r=0;r<3 && q;r++){
       for(auto&z:fixeds)if(!prop(p,z,false)){q=false;break;}
       q&=p.tighten();
     }
     if(q)live.push_back(p);
   }
 }
}
using ll=long long;
ll nodes, cliques;
int goal=8;
vector<int> chosen;
bool check(){
 Box tmp[10];
 int n=chosen.size();
 for(int i=0;i<n;i++)tmp[i]=live[chosen[i]];
 for(int r=0;r<6;r++){
    for(int i=0;i<n;i++){
      if(r%2==1)for(auto&z:fixeds)if(!prop(tmp[i],z,false))return false;
      for(int j=0;j<i;j++)if(!prop(tmp[i],tmp[j]))return false;
      if(!tmp[i].tighten())return false;
    }
 }
 return true;
}
bool go(vector<int>&P){
 nodes++;
 int need=goal-chosen.size();
 if(need==0){cliques++;return check();}

 vector<vector<int>> colors;
 for(int v:P){
   int i=0;
   for(;i<(int)colors.size();i++){
    bool all=true;
    for(int w:colors[i])if(ok(live[v],live[w])){all=false;break;}
    if(all)break;
   }
   if(i==(int)colors.size())colors.emplace_back();
   colors[i].push_back(v);
 }
 if((int)colors.size()<need)return false;
 for(int i=colors.size()-1;i>=need-1;i--){
    for(int v:colors[i]){
      vector<int> Q;
      for(int j=0;j<i;j++)for(int w:colors[j])if(ok(live[v],live[w]))Q.push_back(w);
      chosen.push_back(v);
      if((int)Q.size()>=need-1 && (chosen.size()<3||check()) && go(Q))return true;
      chosen.pop_back();
    }
 }
 return false;
}
bool solve(int m,int d,int t,int e,int f,int h,int g){
 setup(m,d,t,e,f,h,g);
 chosen.clear();nodes=cliques=0;
 vector<int>P(live.size());iota(P.begin(),P.end(),0);
 vector<int>b(P.size());
 for(int i:P)for(int j:P)if(ok(live[i],live[j]))b[i]++;
 sort(P.begin(),P.end(),[&](int i,int j){return b[i]>b[j]||(b[i]==b[j]&&i<j);});
 bool yes=go(P);
 cout<<sign1<<' '<<sign2<<' '<<goal<<' '<<d<<' '<<h<<' '<<e<<' '<<live.size()<<' '<<yes<<' '<<nodes<<' '<<cliques<<'\n';

 return yes;
}
int grade(int i){return (i>=-1)+(i>1);}
int main(){
 init();
 for(int n:{1,-1})for(int p:{1,-1}){
 if(n==-1&&p==-1)continue; // reflect y; effective d pair (d,h) maps to (-h,-d)
 sign1=n;sign2=p;
 goal=9;
 for(int d:{-200000,200000})for(int h:{-200000,200000}){
   if(solve(80000,d,0,200000,200000,h,0))return 1;
 }
 goal=8;
 for(int i=-7;i<=7;i+=2)for(int j=-7;j<=7;j+=2){
    if(grade(i)>=grade(j)){
       if(solve(80000,i*50000,0,50000,200000,j*50000,0))return 2;
    }
 }
 }
 sign1=sign2=1;
 // The positive one-wedge calibration must not be excluded.
 if(!solve(80000,-350000,0,50000,200000,350000,0))return 3;
}

