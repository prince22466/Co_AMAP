// Ordered hard-square contact beam. No incumbent input and no local fitting.
#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <unordered_set>
#include <vector>
#include <cstdint>
using namespace std;
constexpr double W=8.822188, EPS=1.e-9;
constexpr int BEAM=384, NUM=25;
struct P{
    double x,y;
    P operator+(P b)const{return {x+b.x,y+b.y};}
    P operator-(P b)const{return {x-b.x,y-b.y};}
    P operator*(double k)const{return {x*k,y*k};}
    double sum()const{return x+y;}
};
P xy(double x,double y){return {x,y};}
double dot(P a,P b){return a.x*b.x+a.y*b.y;}
double det(P a,P b){return a.x*b.y-a.y*b.x;}
double norm(P a){return dot(a,a);}
bool order(P a,P b){return a.x!=b.x?a.x<b.x:a.y<b.y;}
struct Edge{P a,b;};
struct Seat{P p;int g;};
double ang[10],wall[10],sep[10][10];
P axis[10];vector<Edge> delta[10][10];
vector<Seat> bank;
vector<Edge> fixedEdges[10];
vector<P> fixedVertices[10];
vector<Edge> hull(int m,int n){
    vector<P>a;
    for(int mask=0;mask<16;mask++){
        P p={0,0};
        for(int i=0;i<4;i++){
            P t=axis[i<2?m:n];if(i&1)t={-t.y,t.x};
            p=p+t*((mask>>i)&1?.5:-.5);
        }a.push_back(p);
    }
    sort(a.begin(),a.end(),order);vector<P> h;
    for(int side=0;side<2;side++){
        int start=h.size();
        for(P q:a){
            while((int)h.size()>=start+2 && det(h.back()-h[h.size()-2],q-h.back())<=1.e-11)h.pop_back();
            if(h.empty() || norm(h.back()-q)>1.e-19)h.push_back(q);
        }
        h.pop_back();reverse(a.begin(),a.end());
    }
    vector<Edge> e;for(size_t i=0;i<h.size();i++)e.push_back({h[i],h[(i+1)%h.size()]});return e;
}
bool cross(Edge e,Edge f,double &t){
    P a=e.b-e.a,b=f.b-f.a,c=f.a-e.a;double den=det(a,b);
    if(abs(den)<1e-12)return false;
    t=det(c,b)/den;if(t< -1e-10||t>1+1e-10)return false;
    double v=det(c,a)/den;return v>=-1e-10&&v<=1+1e-10;
}
bool clash(P p,int g,Seat seat){
    P d=p-seat.p;if(norm(d)>2.00001)return false;
    int a=seat.g;double t=sep[a][g]-EPS;
    return abs(dot(axis[g],d))<t && abs(det(axis[g],d))<t &&
           abs(dot(axis[a],d))<t && abs(det(axis[a],d))<t;
}
bool clearBank(P p,int g){
    if(min({p.x,p.y,W-p.x,W-p.y})<wall[g]-EPS)return false;
    for(auto b:bank)if(clash(p,g,b))return false;
    return true;
}
void make_boundary(int g){
    vector<Edge> lines;
    for(auto b:bank)for(auto e:delta[g][0])lines.push_back({b.p+e.a,b.p+e.b});
    double h=wall[g],k=W-h;
    lines.insert(lines.end(),{{{h,h},{k,h}},{{k,h},{k,k}},{{k,k},{h,k}},{{h,k},{h,h}}});
    for(auto e:lines){
        vector<double> knots={0.,1.};double t;
        for(auto f:lines)if(cross(e,f,t))knots.push_back(t);
        sort(knots.begin(),knots.end());P d=e.b-e.a;
        for(size_t j=0;j<knots.size();j++){
            P x=e.a+d*knots[j];if(clearBank(x,g))fixedVertices[g].push_back(x);
            if(j==0 || knots[j]-knots[j-1]<1e-10)continue;
            P y=e.a+d*knots[j-1];
            if(clearBank((x+y)*.5,g))fixedEdges[g].push_back({x,y});
        }
    }
    auto &v=fixedVertices[g];sort(v.begin(),v.end(),order);
    v.erase(unique(v.begin(),v.end(),[](P x,P y){return norm(x-y)<1e-18;}),v.end());
}
void init(bool stagger){
    double rad=acos(-1.)/180.;
    ang[1]=atan(.5);ang[2]=30*rad;ang[3]=atan(.75);ang[4]=41*rad;ang[5]=45*rad;
    for(int i=6;i<10;i++)ang[i]=-ang[10-i];
    for(int i=0;i<10;i++){
        axis[i]={cos(ang[i]),sin(ang[i])};
        wall[i]=.5*(abs(axis[i].x)+abs(axis[i].y));
    }
    for(int i=0;i<10;i++)for(int j=0;j<10;j++){
        sep[i][j]=(1+abs(cos(ang[i]-ang[j]))+abs(sin(ang[i]-ang[j])))*.5;
        delta[i][j]=hull(i,j);
    }
    for(int j=0;j<6;j++){
        int limit=6-j+(stagger?(j<3?1:-1):0);
        for(int i=0;i<limit;i++){
            bank.push_back({{i+.5,W-.5-j},0});
            bank.push_back({{W-.5-i,j+.5},0});
        }
    }
    bank.push_back({{.5,.5},0});bank.push_back({{W-.5,W-.5},0});
    for(int i=1;i<10;i++)make_boundary(i);
}
struct State{array<Seat,NUM> s{};};
struct Child{int base;Seat last;double score;uint64_t key,head;};
uint64_t bucket(Seat z){
    return (uint64_t(llround(z.p.x*16.))*151+uint64_t(llround(z.p.y*16.)))*10+z.g;
}
void expand(const State &S,int d,int id,vector<Child>&pool){
    const auto &s=S.s;
    double floor=d?s[d-1].p.sum():0.,roof=2*W;
    int q=d;while(q>0&&floor-s[q-1].p.sum()<2.00001)q--;
    vector<Seat> options;options.reserve(256);
    for(int g=1;g<=9;g++){
        auto keep=[&](P x){
            double u=x.sum();if(u<floor-EPS||u>roof+EPS)return;
            for(int j=d-1;j>=q;j--)if(clash(x,g,s[j]))return;
            if(!clearBank(x,g))return;
            options.push_back({x,g});roof=min(roof,u+1.55);
        };
        for(P x:fixedVertices[g])keep(x);
        Edge line={{0,floor},{floor,0}};
        vector<Edge> active;active.reserve(64);
        double t;
        for(int j=q;j<d;j++){
            size_t previous=active.size();
            for(auto e:delta[g][s[j].g]){
                e.a=e.a+s[j].p;e.b=e.b+s[j].p;
                if(max(e.a.sum(),e.b.sum())<floor-EPS || min(e.a.sum(),e.b.sum())>roof+EPS)continue;
                keep(e.a);keep(e.b);
                auto hit=[&](Edge f){if(cross(e,f,t))keep(e.a+(e.b-e.a)*t);};
                for(auto f:fixedEdges[g])hit(f);
                for(size_t i=0;i<previous;i++)hit(active[i]);
                hit(line);active.push_back(e);
            }
        }
        if(d>0)for(auto e:fixedEdges[g])if(cross(e,line,t))keep(e.a+(e.b-e.a)*t);
    }
    unordered_set<uint64_t> seen;
    for(auto z:options)if(z.p.sum()<=roof+EPS){
        uint64_t head=bucket(z);if(!seen.insert(head).second)continue;
        uint64_t key=head;
        double score=z.p.sum();
        for(int j=d-1;j>=q;j--){
            double lag=z.p.sum()-s[j].p.sum();
            if(lag>2.00001)break;
            key=key*1000003ULL+bucket(s[j]);
            score+=.14*(2.-lag);
        }
        pool.push_back({id,z,score,key,head});
    }
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    double start=double(clock())/CLOCKS_PER_SEC;
    bool stagger=argv[1][0]=='1';init(stagger);
    vector<State> frontier(1);int d=0;
    for(;d<NUM;d++){
        vector<Child> pool;pool.reserve(60000);
        for(int i=0;i<(int)frontier.size();i++)expand(frontier[i],d,i,pool);
        if(pool.empty())break;
        stable_sort(pool.begin(),pool.end(),[](const Child&a,const Child&b){
            return a.score<b.score;
        });
        vector<State> next;
        unordered_set<uint64_t> heads,keys;
        for(int pass=0;pass<2 && next.size()<BEAM;pass++){
            for(const auto &c:pool){
                if(!pass&&!heads.insert(c.head).second)continue;
                if(!keys.insert(c.key).second)continue;
                State z=frontier[c.base];z.s[d]=c.last;next.push_back(z);
                if(next.size()>=BEAM)break;
            }
        }
        cout<<"step "<<(d+1)<<" "<<pool.size()<<" "<<next.size()<<"\n";
        frontier.swap(next);
        if(double(clock())/CLOCKS_PER_SEC-start>40.){d++;cout<<"timeout\n";break;}
    }
    cout<<setprecision(17);
    for(auto z:bank)cout<<"seat "<<z.p.x<<" "<<z.p.y<<" "<<ang[z.g]<<"\n";
    for(int i=0;i<d;i++){
        auto z=frontier[0].s[i];cout<<"seat "<<z.p.x<<" "<<z.p.y<<" "<<ang[z.g]<<"\n";
    }
    cerr<<"tilted="<<d<<" CPU="<<double(clock())/CLOCKS_PER_SEC-start<<"\n";
}

