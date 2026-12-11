#include <cstdio>
#include <vector>
#include <set>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <map>
using namespace std;
double guard=2e-8, scale=1.000004; struct P{double x,y;};struct T{double x,y,a;};struct H{int slot, i,j,hand,k;vector<T> ts;};
bool hit(T a,T b){double dx=a.x-b.x,dy=a.y-b.y;if(abs(dx)>1.415||abs(dy)>1.415)return false;double r=.5*(1+abs(cos(a.a-b.a))+abs(sin(a.a-b.a)));for(auto w:{a.a,b.a}){double c=cos(w),s=sin(w);if(abs(dx*c+dy*s)>r+guard||abs(-dx*s+dy*c)>r+guard)return false;}return true;}
bool conflict(H a,H b){if(a.slot==b.slot)return true;for(auto u:a.ts)for(auto v:b.ts)if(hit(u,v))return true;return false;}
vector<T> pose(double cx,double cy,int hand,double a){double c=cos(a),s=sin(a);vector<T> t;for(int u=0;u<4;u++){double x=(u-1.5)*scale,y=hand*(u%2-.5)*scale;t.push_back({cx+c*x-s*y,cy+s*x+c*y,a});}return t;}
bool inside(T t,double L){double h=.5*(abs(sin(t.a))+abs(cos(t.a)));return min({t.x,t.y,L-t.x,L-t.y})>h+guard;}
int main(int argc,char**argv){int mode=argc>1?atoi(argv[1]):0; if(argc>2)guard=atof(argv[2]); if(mode==3)scale=1.080004; const double L=16.99,base[]={.105,.075,.132,.095},pitch[]={1.003,.986,.965,.972};double A=base[mode],p=pitch[mode],c=cos(A),s=sin(A);vector<H> all;vector<pair<int,int>> delta;int S=0;ofstream f("states.txt");f<<setprecision(17);for(int i=-4;i<=4;i++)for(int j=-7;j<=7;j++)for(int hand:{-1,1}){double x=(4*i+.31)*p,y=(2*j+.19)*p,wx=L/2+c*x-s*y,wy=L/2+s*x+c*y;int k=0;vector<H> G;set<vector<double>> seen;for(double a:(mode==3?vector<double>{-.065,-.015,0.,.015,.065}:vector<double>{-.10,-.037,0.,.037,.10}))for(int move=0;move<5;move++){double dx=move==1?.125:move==2?-.125:0,dy=move==3?.105:move==4?-.105:0;H h{S,i,j,hand,k++,{}};auto t=pose(wx+c*dx-s*dy,wy+s*dx+c*dy,hand,A+a);for(auto u:t)if(inside(u,L))h.ts.push_back(u);if(h.ts.size())G.push_back(h);}if(!G.empty()){S++;for(auto h:G){f<<all.size()<<' '<<h.slot<<' '<<i<<' '<<j<<' '<<hand<<' '<<h.k<<' '<<h.ts.size();for(auto t:h.ts)f<<' '<<t.x<<' '<<t.y<<' '<<t.a;f<<'\n';all.push_back(h);}}}
 FILE*fp=fopen("edges.txt","w");for(int l=0;l<(int)all.size();l++)for(int r=0;r<l;r++){auto &a=all[l],&b=all[r];if(a.slot==b.slot||abs(a.i-b.i)>1||abs(a.j-b.j)>1)continue;if(conflict(a,b))fprintf(fp,"%d %d\n",r,l);}fclose(fp);
}
