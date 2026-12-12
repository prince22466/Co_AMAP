#include<cmath>
#include<filesystem>
#include<vector>
#include<map>
#include<set>
#include<fstream>
#include<iostream>
#include<algorithm>
using namespace std;struct C{double x,y,r;unsigned m;};int main(){double p=acos(-1.),phi[24],S[24][24];for(int i=0;i<24;i++)phi[i]=(i+.5)*p/48-p/4;for(int a=0;a<24;a++)for(int b=0;b<24;b++)S[a][b]=.5*(1+abs(sin(phi[a]-phi[b]))+abs(cos(phi[a]-phi[b])));long files=0,cells=0,pairs=0;double worst=1;for(auto it:filesystem::directory_iterator("proofs")){if(it.path().extension()!=".txt")continue;map<int,vector<C>> rows;set<pair<double,double>> seen;C z;int k;ifstream f(it.path());while(f>>k>>z.x>>z.y>>z.r>>z.m){if(k<0||!z.m||z.m>=(1u<<24)||!seen.emplace(z.x,z.y).second||z.r<=.012||z.r>.15)return 2;rows[k].push_back(z);cells++;}if(!f.eof())return 3;files++;for(auto &[idx,v]:rows)for(int i=0;i<v.size();i++)for(int j=0;j<i;j++){double x=v[i].x-v[j].x,y=v[i].y-v[j].y,m[24];for(int a=0;a<24;a++)m[a]=max(abs(cos(phi[a])*x+sin(phi[a])*y),abs(-sin(phi[a])*x+cos(phi[a])*y));double w=10;for(unsigned one=v[i].m;one;one&=one-1)for(unsigned two=v[j].m;two;two&=two-1){int a=__builtin_ctz(one),b=__builtin_ctz(two);w=min(w,S[a][b]-max(m[a],m[b])-v[i].r-v[j].r);}if(w<=0)return 5;worst=min(worst,w);pairs++;}}cout<<files<<' '<<cells<<' '<<pairs<<' '<<worst<<'\n';}
