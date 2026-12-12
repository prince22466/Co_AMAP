#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
struct V{double x,y,c;int u,v;};
extern "C" double build(const double* bank,double a,double yf,double* poses){
 const double L=5.94,co=cos(a),si=sin(a),h=.5*(fabs(co)+fabs(si)),H=h+.5;
 const double x0=-.5*L+h, y0=(L-2*h)*(yf-.5);std::vector<V>s;int root=-1;int lookup[19][19];std::fill(&lookup[0][0],&lookup[0][0]+361,-1);
 for(int u=-8;u<=8;u++)for(int v=-8;v<=8;v++){
   double x=x0+co*u-si*v,y=y0+si*u+co*v;
   double w=std::max(0.,std::max(fabs(x),fabs(y))+h-L/2);
   if(w>.46)continue;
   double cost=1.5*w*w;
   for(int i=0;i<15;i++){double dx=x-bank[2*i],dy=y-bank[2*i+1];
     double dep=H-std::max(std::max(fabs(dx),fabs(dy)),std::max(fabs(co*dx+si*dy),fabs(-si*dx+co*dy)));
     if(dep>0)cost+=dep*dep;}
   if(u==0&&v==0)root=s.size();
   lookup[u+9][v+9]=s.size();s.push_back({x,y,cost,u,v});
 }
 const int n=s.size();if(root<0||n<14)return 1e5;
 std::vector<int> cnt(n,0);std::vector<bool> used(n,false);int q=root;
 double sum=0;int bonds=0;
 for(int k=0;k<14;k++){
  if(q<0)return 1e5;
  poses[2*k]=s[q].x;poses[2*k+1]=s[q].y;used[q]=true;sum+=s[q].c;bonds+=cnt[q];
  int x=s[q].u+9,y=s[q].v+9;for(auto dv:{std::array<int,2>{1,0},{-1,0},{0,1},{0,-1}}){int j=lookup[x+dv[0]][y+dv[1]];if(j>=0)cnt[j]++;}
  double best=1e5;q=-1;
  for(int j=0;j<n;j++)if(!used[j]&&cnt[j]){double z=s[j].c-.008*(cnt[j]-1)+.00003*(s[j].u*s[j].u+s[j].v*s[j].v);if(z<best){best=z;q=j;}}
 }
 return sum+.007*std::max(0,18-bonds);
}
