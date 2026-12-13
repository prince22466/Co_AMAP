// Count + two free disk reception. All coordinates are integer intervals in units 1e-7.
#include <bits/stdc++.h>
using namespace std;
using i64=long long;
constexpr int M=10000000,Z=9998000,R=6980000,W=176930430,C=(W-Z)/2,A=(W-M)/2;
struct Pt{int x,y;};
struct Box{int x,X,y,Y;};
struct Seat{int sec,i,j,s,t,x,y,a,b;};
vector<Pt> panel;
vector<Seat> paid,H,V;
int skip=-1,skip2=-1,skip3=-1;vector<Seat> U,T;
vector<vector<Seat>> chains[2];int axis=-1;
int nos[4]={6,11,11,6};
i64 sq(int a){return i64(a)*a;}
int low(int x,int X,int p,int P){return max({0,x-P,p-X});}
int high(int x,int X,int p,int P){return max({abs(x-P),abs(p-X)});}
int isq(i64 x){int a=sqrt((double)x);while(sq(a)>x)a--;while(sq(a+1)<=x)a++;return a;}
Box box(const Seat&a){
 int x=a.x-a.s*a.a,y=a.y-a.t*a.b;
 return{min(a.x,x),max(a.x,x),min(a.y,y),max(a.y,y)};}
// Every T disk in this box meets a retained inscribed obstacle? Strict inequalities only.
bool fixed(const Box&q){
 for(int i=0;i<120;i++)if(i!=skip&&i!=skip2&&i!=skip3){
    Pt p=panel[i];int x=p.x+p.y,y=p.x-p.y;
    int a=max(0,high(q.x+q.y,q.X+q.Y,x,x)-R);
    int b=max(0,high(q.x-q.Y,q.X-q.y,y,y)-R);
    if(sq(a)+sq(b)<sq(M)/2)return false;
 }
 for(auto &s:paid){
    auto h=box(s);int a=max(0,high(q.x,q.X,h.x,h.X)-Z/2),b=max(0,high(q.y,q.Y,h.y,h.Y)-Z/2);
    if(sq(a)+sq(b)<sq(M)/4)return false;
 }
 return true;
}
// Return an OPEN forbidden interval for the longitudinal offset against this disk box.
pair<int,int> forbid(const Seat&a,Box q,bool horizontal){
 auto h=box(a);
 if(!horizontal){swap(q.x,q.y);swap(q.X,q.Y);swap(h.x,h.y);swap(h.X,h.Y);}
 int b=max(0,high(q.y,q.Y,h.y,h.Y)-Z/2);
 if(b>=M/2)return {0,0};
 int r=Z/2+isq(sq(M)/4-sq(b));
 int s=horizontal?a.s:a.t,p=horizontal?a.x:a.y;
 int lo=s*(p-q.x),hi=s*(p-q.X);
 return {max(lo,hi)-r,min(lo,hi)+r};
}
// An ordered chain has nondecreasing offsets; jump past either forbidden interval.
bool members(const Box&A,const Box&B){
 int a=0,b=0;
 for(int k=0;k<2;k++){
    auto &S=k?V:H;int &z=k?b:a;
    for(auto &s:S){
        auto x=forbid(s,A,!k),y=forbid(s,B,!k);
        if(y<x)swap(x,y);
        for(auto p:{x,y})if(z>p.first&&z<p.second)z=p.second;
        if(z>=(int)Z ||z>(k?s.b:s.a))return false;
    }
 }
 // The leading arms of an unfilled bin must not collide at their inner ends.
 if(!V.empty()&&!H.empty()&&a>V.back().a&&b>H.back().b)return false;
 if(skip2>=0)for(int k=0;k<2;k++)for(auto &S:chains[k]){
      int z=0;
      for(auto &s:S){
        auto x=forbid(s,A,!k),y=forbid(s,B,!k);
        if(y<x)swap(x,y);
        for(auto p:{x,y})if(z>p.first&&z<p.second)z=p.second;
        if(z>=Z||z>(k?s.b:s.a))return false;
      }
 }
 // Two opposing chains, anchored at the same physical wall.
 if(axis>=0){
    int sum=0;
    for(int k=0;k<2;k++){
      auto &S=k?U:T;int z=0;
      for(auto &s:S){
        auto x=forbid(s,A,!axis),y=forbid(s,B,!axis);
        if(y<x)swap(x,y);
        for(auto p:{x,y})if(z>p.first&&z<p.second)z=p.second;
        if(z>=Z||z>(axis?s.b:s.a))return false;
      }
      sum+=z;
    }
    if(sum>W-17*Z)return false;
 }
 return true;
}
int nodes,passes,work,deep,open;
vector<Box> lefts;
array<Box,2> divide(Box q){
 Box p=q;
 if(q.X-q.x>=q.Y-q.y){q.X=p.x=(q.x+q.X)/2;}
 else q.Y=p.y=(q.y+q.Y)/2;
 return{q,p};
}
int size(Box q){return max(q.X-q.x,q.Y-q.y);}
void single(Box q){
 nodes++;
 if(!fixed(q)||!members(q,q))return;
 if(size(q)<=600000){lefts.push_back(q);return;}
 for(Box p:divide(q))single(p);
}
bool enough(Box p,Box q){
 return sq(high(p.x,p.X,q.x,q.X))+sq(high(p.y,p.Y,q.y,q.Y))>=sq(M);}
bool solve(Box a,Box b,int depth){
 work++;deep=max(deep,depth);
 if(!enough(a,b))return true;
 if(!members(a,b))return true;
 if(depth>32||work>40000){
    if(open++==0)cerr<<"unresolved "<<a.x<<" "<<a.X<<" "<<a.y<<" "<<a.Y<<" | "<<b.x<<" "<<b.X<<" "<<b.y<<" "<<b.Y<<endl;
    return false;
 }
 if(size(a)<size(b))swap(a,b);
 for(auto c:divide(a))if(fixed(c)&&!solve(c,b,depth+1))return false;
 return true;
}
// Bound inward travel of every last-rank z-post by a closed tiling.
vector<Seat> make(int d){
 vector<Seat> seats;
 for(int g=0;g<4;g++)for(int i=0;i<nos[g];i++)for(int j=0;j+i<nos[g];j++){
    int s=g>=2?-1:1,t=g%2?-1:1;
    int x=s*(C-i*Z),y=t*(C-j*Z);
    Seat a{g,i,j,s,t,x,y,Z,Z};
    if(i+j==nos[g]-1){
     auto h=box(a);vector<Pt> near;
     for(int k=0;k<120;k++)if(k!=d&&k!=skip2&&k!=skip3){
        auto p=panel[k];
        if(low(h.x,h.X,p.x,p.x)<2*M&&low(h.y,h.Y,p.y,p.y)<2*M)near.push_back(p);
     }
     int ma=-1,mb=-1;
     for(int u=0;u<64;u++)for(int v=0;v<64;v++){
        int dx=x-s*(u*Z/64),dy=y-t*(v*Z/64),a1=(u+1)*Z/64,b1=(v+1)*Z/64;
        bool ok=true;
        for(auto p:near){
            int lx=max(0,max(abs(dx-p.x),abs(x-s*a1-p.x))-Z/2);
            int ly=max(0,max(abs(dy-p.y),abs(y-t*b1-p.y))-Z/2);
            if(lx+ly<R){ok=false;break;}
        }
        if(ok){ma=max(ma,a1);mb=max(mb,b1);}
     }
     if(ma<0||mb<0)ma=mb=Z; // no exclusion needed if an end is empty
     a.a=ma;a.b=mb;
    }
    seats.push_back(a);
 }
 return seats;
}
int main(){
 int x,y;for(int k=0;k<120;k++){cin>>x>>y;panel.push_back({x,y});}
 auto base=make(-1);
 assert(base.size()==174);
 for(int k=0;k<366;k++){
    int d=k<174?-1:k-174;vector<Box> hulls(k<294?0:(k>=336?2:1));skip2=skip3=-1;
    if(k>=294){cin>>d>>skip2;if(k>=336){cin>>skip3;assert(skip3<120&&skip3>=0);}for(auto&spill:hulls)cin>>spill.x>>spill.X>>spill.y>>spill.Y; assert(cin&&skip2<120&&d>=0&&d<120);}
    skip=d;
    auto Q=skip<0?base:make(skip);
    int ii=-1,jj=-1,g=-1;if(k<174){ii=Q[k].i;jj=Q[k].j;g=Q[k].sec;}
    H.clear();V.clear();paid.clear();lefts.clear();work=passes=open=nodes=deep=0;
    for(auto a:Q){
      if(a.sec==g&&a.i==ii&&a.j==jj)continue;
      bool h=a.sec==g&&a.j==jj&&a.i<ii,v=a.sec==g&&a.i==ii&&a.j<jj;
      for(auto &b:Q)if(b.sec==a.sec){
        if(!h&&a.j==b.j&&a.i<b.i)a.a=min(a.a,b.a);
        if(!v&&a.i==b.i&&a.j<b.j)a.b=min(a.b,b.b);
      }
      paid.push_back(a);
      if(h)H.push_back(a);
      if(v)V.push_back(a);
    }
    T.clear();U.clear();axis=-1;
    if(skip2>=0){
       for(auto spill:hulls){bool ok=false;
       for(int r=0;r<4;r++){
         int s=r>=2?-1:1,t=r%2?-1:1;
         int x=C-max(s*spill.x,s*spill.X),y=C-max(t*spill.y,t*spill.Y);
         int a=x/Z,b=y/Z,dl=C-min(s*spill.x,s*spill.X)-a*Z,dm=C-min(t*spill.y,t*spill.Y)-b*Z;
         if(a+b==nos[r]&&dl<Z&&dm<Z){
           assert(!ok&&a>0&&b>0);ok=true;
           for(auto &p:paid)if(p.sec==r){
              if(p.j==b)p.a=min(p.a,dl);
              if(p.i==a)p.b=min(p.b,dm);
           }
           paid.push_back({r,a,b,s,t,s*(C-a*Z),t*(C-b*Z),dl,dm});
         }
       }
       assert(ok);}
       for(int q=0;q<2;q++){
         chains[q].clear();
         for(int r=0;r<4;r++)for(int v=0;v<nos[r];v++){
            vector<Seat>S;for(auto u:paid)if(u.sec==r&&(q?u.i:u.j)==v)S.push_back(u);
            for(int j=0;j<(int)S.size();j++)assert((q?S[j].j:S[j].i)==j);
            chains[q].push_back(S);
         }
       }
    }
    auto tip=[](int j){return j>=0&&max(abs(panel[j].x),abs(panel[j].y))>74000000;};
    if(tip(skip)||tip(skip2)||tip(skip3)){
       int skip=tip(::skip)?::skip:(tip(skip2)?skip2:skip3);
       bool vertical=abs(panel[skip].x)>abs(panel[skip].y); axis=vertical;
       for(auto a:paid){
         
         if(vertical ? (a.i==0&&a.s*panel[skip].x>0):(a.j==0&&a.t*panel[skip].y>0)){
           assert((vertical?a.a:a.b)<=Z); // physical offset is strictly <Z by bin ownership
           if((vertical?a.t:a.s)>0)U.push_back(a);else T.push_back(a);
         }
       }
       assert(T.size()+U.size()==17);
       assert(2*Z-(W-16*Z)<Z);
    }
    single({-A,A,-A,A});
    for(int i=0;i<(int)lefts.size()&&!open;i++)for(int j=0;j<i&& !open;j++){
        if(enough(lefts[i],lefts[j])){
            passes++;solve(lefts[i],lefts[j],0);
        }
    }
    cout<<k<<" "<<g<<" "<<ii<<" "<<jj<<" "<<nodes<<" "<<lefts.size()<<" "<<passes<<" "<<work<<" "<<deep<<" "<<open<<'\n';
 }
}
