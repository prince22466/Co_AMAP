#include<vector>
#include<map>
#include<iostream>
#include<fstream>
using namespace std;int main(){ifstream f("local.txt");int base,n,k,m;f>>base>>n;vector<int> b(1<<n);for(int i=0;i<b.size();i++)b[i]=base+__builtin_popcount(i);while(f>>k>>m){vector<int> v(m),cap(1<<m);for(auto &u:v)f>>u;for(auto &u:cap)f>>u;int set=0;for(auto bit:v)set|=1<<bit;vector<int>tab(set+1);for(int i=0;i<cap.size();i++){int ix=0;for(int j=0;j<m;j++)if(i>>j&1)ix|=1<<v[j];tab[ix]=cap[i];}for(int i=0;i<b.size();i++)b[i]+=tab[i&set];}
vector<int>ban;ifstream bans("ban.txt");int value;while(bans>>value)ban.push_back(value);map<int,int> h;int best=0;for(int i=0;i<b.size();i++){bool ok=true;for(int mask:ban)if((i&mask)==mask)ok=false;if(!ok)b[i]=0;h[b[i]]++;best=max(best,b[i]);}for(auto [k,v]:h)cout<<k<<' '<<v<<'\n';ofstream out("masks.txt");int ctr=0;for(int i=0;i<b.size();i++)if(b[i]==best){out<<i<<'\n';if(++ctr>=6)break;}}
