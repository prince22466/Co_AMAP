#include <bits/stdc++.h>
using namespace std;
struct P {double x,y; P operator+(P b)const{return {x+b.x,y+b.y};} P operator-(P b)const{return {x-b.x,y-b.y};} P operator*(double f)const{return {x*f,y*f};}};
double cr(P a,P b){return a.x*b.y-a.y*b.x;}
double dt(P a,P b){return a.x*b.x+a.y*b.y;}
double length(P a){return hypot(a.x,a.y);}
bool lexi(P a,P b){return a.x!=b.x?a.x<b.x:a.y<b.y;}
vector<P> hull(vector<P> a){sort(a.begin(),a.end(),lexi);vector<P> h; for(P p:a){while(h.size()>=2&&cr(h.back()-h[h.size()-2],p-h.back())<1e-13)h.pop_back();h.push_back(p);}size_t m=h.size();for(int i=(int)a.size()-2;i>=0;i--){P p=a[i];while(h.size()>m&&cr(h.back()-h[h.size()-2],p-h.back())<1e-13)h.pop_back();h.push_back(p);}h.pop_back();return h;}
struct Tile{P p; int a;};
struct Polygon{vector<P> p,d,in; vector<double> b; double w;};
using Layout=vector<Tile>;
const double enlarged=1.+1.8e-7;
const double PI=acos(-1);
vector<double> angles,w;
vector<vector<Polygon>> kernel;
void init(int kind){
    if(kind==0)angles={0,PI/4};
    if(kind==1)angles={0,PI/4,PI/8,-PI/8,PI/12,-PI/12,PI/6,-PI/6};
    if(kind==2)angles={0,PI/4,atan(1./2),-atan(1./2),atan(1./3),-atan(1./3),atan(1./4),-atan(1./4),atan(2./3),-atan(2./3)};
    int na=angles.size();vector<vector<P>> sq(na);w.clear();
    for(int a=0;a<na;a++){
        double c=cos(angles[a])*enlarged*.5,s=sin(angles[a])*enlarged*.5;
        P u{c,s},v{-s,c};sq[a]={u+v,u-v,v-u,(u+v)*-1};w.push_back(c+abs(s));
    }
    kernel.assign(na,vector<Polygon>(na));
    for(int a=0;a<na;a++)for(int b=0;b<na;b++){
        auto &q=kernel[a][b]; vector<P> sum;for(P p:sq[a])for(P u:sq[b])sum.push_back(p+u);
        q.p=hull(sum); q.w=w[a]+w[b];
        for(int i=0;i<q.p.size();i++){P u=q.p[(i+1)%q.p.size()]-q.p[i]; q.d.push_back(u); P v{-u.y/length(u),u.x/length(u)};q.in.push_back(v);q.b.push_back(dt(v,q.p[i]));}
    }
}
struct Obstacle{P center;const Polygon *q;};
struct Candidate{Tile t;int contacts,nearhits;double small_support, exposure, score;};
struct Rules{bool corner; bool strictcorner; int target; int trial; int altmode; int suspension; double tilt, noise, grav, lattice; bool sparse;};
size_t next_rand(size_t &s){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
double random01(size_t &s){return ((next_rand(s)>>11)&((1ULL<<53)-1))*0x1.0p-53;}
uint64_t mix(uint64_t a){a^=a>>30;a*=0xbf58476d1ce4e5b9ULL;a^=a>>27;a*=0x94d049bb133111ebULL;return a^(a>>31);}
uint64_t pack(P p){long long x=llround(p.x*1e7), y=llround(p.y*1e7);return (uint64_t(x)<<32)^uint32_t(y);}
pair<int, double> evaluate(P p,const vector<Obstacle> &obs){
    int exact=0;double support=0;
    for(const auto &q:obs){
        P u=p-q.center;
        if(abs(u.x)>q.q->w+.27||abs(u.y)>q.q->w+.27)continue;
        double gap=-1e30;
        for(int j=0;j<q.q->p.size();j++)gap=max(gap,q.q->b[j]-dt(u,q.q->in[j]));
        if(gap<-3e-9)return {-1,0};
        if(gap<2e-7)exact++;
        if(gap<.15){support+=1-gap/.15;}
    }
    return {exact,support};
}
vector<Candidate> next(const Layout &arr, double L,const Rules &r,size_t &seed){
    vector<Candidate> out; int idx=arr.size(),current_tilt=0;
    for(auto t:arr)current_tilt+=t.a!=0;
    // At L<k at most (k-1)^2 upright pieces. Enforce only when reaching fixed target with remaining places.
    int ma=(int)(ceil(L)-1); ma*=ma;
    int mandatory=max(0,r.target-ma);
    int ndir=r.corner?1:4;
    int primary=r.corner?0:int(next_rand(seed)%ndir);
    for(int a=0;a<angles.size();a++){
        if(a==0&&current_tilt+r.target-idx-1<mandatory)continue;
        double lo=w[a],hi=L-lo;
        if(lo>hi)continue;
        vector<Obstacle> obs;
        for(auto t:arr)obs.push_back({t.p,&kernel[a][t.a]});
        unordered_set<uint64_t> seen;
        auto emit=[&](P p){
            if(p.x<lo-2e-9||p.y<lo-2e-9||p.x>hi+2e-9||p.y>hi+2e-9)return;
            auto hash=pack(p);
            if(!seen.insert(hash).second)return;
            auto [count,support]=evaluate(p,obs);
            if(count<0)return;
            double nearwall=min({p.x-lo,p.y-lo,hi-p.x,hi-p.y});
            int wall=(p.x-lo<2e-7)+(p.y-lo<2e-7)+(hi-p.x<2e-7)+(hi-p.y<2e-7);
            double distance[4]={p.x+p.y,(L-p.x)+p.y,p.x+(L-p.y),2*L-p.x-p.y};
            if(r.strictcorner&&wall+count<2&&!(r.suspension&&idx==0))return;
            double axisBonus=0;
            if(r.lattice>0){
                double kx=abs(p.x-.5-round(p.x-.5)),ky=abs(p.y-.5-round(p.y-.5));
                axisBonus=r.lattice*(kx+ky);
            }
            double d=distance[primary];
            // Independent choices include near-contact support, exposed wall, and deliberately varied tilt.
            double aBonus=a ? r.tilt + .07*abs(angles[a]) : 0;
            double gravity=r.grav*d;
            double score=(.42+.1*r.altmode)*count+.30*support+(.45-.11*r.altmode)*wall
                -gravity+aBonus-axisBonus-.09*nearwall+r.noise*(random01(seed)-.5);
            out.push_back({{p,a},count+wall,0,support,nearwall,score});
        };
        emit({lo,lo});emit({lo,hi});emit({hi,lo});emit({hi,hi});
        if(r.suspension&&idx<2){
            // A not-yet-built square supplies a prospective support in the
            // configuration-space construction, not a blocking obstacle.
            // The first real tile can therefore be born away from any wall.
            if(a>0){
                const auto &q=kernel[a][0];
                emit({L*.5,L*.5});
                for(int sx:{1,-1})for(int sy:{1,-1})for(int ix=0;ix<=min(2,int(L)-3);ix++)for(int iy=0;iy<=min(2,int(L)-3);iy++){
                    double ax=(.5+ix)*enlarged,ay=(.5+iy)*enlarged;
                    P pivot{sx==1?ax:L-ax,sy==1?ay:L-ay};
                    for(double dx:{.5,1.,2.})for(double dy:{.5,1.,2.}){
                        if(dx!=1&&dy!=1)continue;
                        P v{sx*dx,sy*dy};
                        double radius=1e30;
                        for(int j=0;j<q.p.size();j++){
                            double d=dt(v,q.in[j]);
                            if(d<-1e-12)radius=min(radius,q.b[j]/d);
                        }
                        if(radius<1e10)emit(pivot+v*(radius+2e-8));
                    }
                }
            }
        }
        auto crosswall=[&](P p,P d,double v,int dim){
            double denom=dim?d.y:d.x;
            if(abs(denom)<1e-12)return;
            double u=(v-(dim?p.y:p.x))/denom;
            if(u>=-2e-9&&u<=1+2e-9)emit(p+d*u);
        };
        for(int i=0;i<obs.size();i++){
            const auto o=obs[i];const auto &q=*o.q;
            for(int j=0;j<q.p.size();j++){
                P p=o.center+q.p[j],d=q.d[j];
                emit(p);
                crosswall(p,d,lo,0);crosswall(p,d,lo,1);
                crosswall(p,d,hi,0);crosswall(p,d,hi,1);
            }
            for(int k=0;k<i;k++){
                const auto o2=obs[k];const auto &q2=*o2.q;
                if(abs(o.center.x-o2.center.x)>q.w+q2.w||abs(o.center.y-o2.center.y)>q.w+q2.w)continue;
                for(int j=0;j<q.p.size();j++)for(int l=0;l<q2.p.size();l++){
                    P d=q.d[j],e=q2.d[l];
                    double det=cr(d,e);if(abs(det)<1e-11)continue;
                    P p=o.center+q.p[j],delta=o2.center+q2.p[l]-p;
                    double u=cr(delta,e)/det,v=cr(delta,d)/det;
                    if(u>=-2e-9&&u<=1+2e-9&&v>=-2e-9&&v<=1+2e-9)emit(p+d*u);
                }
            }
        }
    }
    return out;
}
struct Node{Layout arr;double quality;double extra;};
uint64_t signature(const Layout &a,double L){
    // Quotient tile permutations and square symmetries; cyclic four-centre feeding is uniform.
    uint64_t best=ULLONG_MAX;
    for(int m=0;m<2;m++)for(int r=0;r<4;r++){
        uint64_t total=0,sx=0;
        for(Tile t:a){
            P p=t.p;double angle=angles[t.a];
            if(m){p.x=L-p.x;angle=-angle;}
            for(int f=0;f<r;f++)p={L-p.y,p.x};
            angle=abs(abs(angle)-PI/4)<1e-8?PI/4:angle;
            uint64_t h=mix(pack(p)^mix((uint64_t)llround(angle*1e7)));total+=h;sx^=h;
        }
        best=min(best,mix(total)^sx);
    }
    return best;
}
double actual_side(const Layout &a){
    double lx=1e20,ly=1e20,ux=-1e20,uy=-1e20;
    for(auto t:a){double radius=w[t.a]/enlarged;lx=min(lx,t.p.x-radius);ly=min(ly,t.p.y-radius);ux=max(ux,t.p.x+radius);uy=max(uy,t.p.y+radius);}
    return max(ux-lx,uy-ly);
}
double novelty(const Layout &a, double L){
    int a0=0,wall=0;double xtot=0,ytot=0,rad=0;bool spatial[25]={};
    for(Tile t:a){a0+=t.a==0;wall+=min({t.p.x,t.p.y,L-t.p.x,L-t.p.y})<w[t.a]+1e-6;xtot+=t.p.x;ytot+=t.p.y;rad+=length(t.p-P{L*.5,L*.5});int i=clamp(int(5*t.p.x/L),0,4)*5+clamp(int(5*t.p.y/L),0,4);spatial[i]=true;}
    return (a.size()-a0)*1000+wall*30+(int)(rad*3)+(int)(abs(xtot-a.size()*L*.5)*3)+(int)(abs(ytot-a.size()*L*.5)*3)+count(spatial,spatial+25,true)*2;
}
int main(int argc,char **argv){
    if(argc!=10){cerr<<"n L kind seed trials beam four onecontact suspension\n";return 2;}
    int n=atoi(argv[1]),kind=atoi(argv[3]),trials=atoi(argv[5]), B=atoi(argv[6]);double L=atof(argv[2]);
    size_t seed=strtoull(argv[4],0,10);bool corner=!atoi(argv[7]),one=atoi(argv[8]);int suspension=atoi(argv[9]);init(kind);
    Layout best; int successes=0;double best_side=1e30;long long generated=0;vector<int> counts(n+1);vector<Layout> milestones(n+1),elite;
    for(int trial=0;trial<trials;trial++){
        Rules r{corner,!one,n,trial,trial%3,suspension,-.24+.85*(trial%7)/6.,.45+1.6*random01(seed),corner?.8:.08+.38*random01(seed),0,false};
        if(!corner&&trial>=trials/2){r.tilt=.28+.73*random01(seed);r.grav=.08+.49*random01(seed);}
        vector<Node> nodes{{{},0,0}}; int reached=0;
        for(int step=0;step<n;step++){
            vector<Node> joint;
            for(auto &node:nodes){
                auto c=next(node.arr,L,r,seed);generated+=c.size();
                if(c.empty())continue;
                if(suspension&&step==0){
                    for(auto &t:c){
                        bool inside=t.exposure>0.15;
                        if(inside&&(trial%3!=0)) t.score+=1.2;
                        if(inside&&trial%6==1 && t.t.a==1) t.score+=.8;
                        if(inside&&trial%6==2 && t.t.a>=2) t.score+=.65;
                    }
                }
                sort(c.begin(),c.end(),[](auto &a,auto &b){return a.score>b.score;});
                int keep=min((int)c.size(),B>1?14:1);
                for(int i=0;i<keep;i++){
                    auto a=node.arr;a.push_back(c[i].t);
                    // Topology diversity is imposed after this local value, and not added as a fitness gain.
                    joint.push_back({move(a),node.quality*.91+c[i].score,double(c[i].contacts)});
                }
            }
            if(joint.empty())break;
            sort(joint.begin(),joint.end(),[](auto &a,auto &b){return a.quality>b.quality;});
            unordered_set<uint64_t> unique;unordered_map<int,int> ns;
            nodes.clear();
            for(auto &node:joint){
                int group=novelty(node.arr,L);if(B>1&&ns[group]>=max(3,B/12))continue;
                if(!unique.insert(signature(node.arr,L)).second)continue;
                ns[group]++;nodes.push_back(move(node));if(nodes.size()==B)break;
            }
            reached=step+1;
            if((int)best.size()<reached){best=nodes.front().arr;best_side=actual_side(best);cerr<<"count "<<reached<<" trial "<<trial<<" generated "<<generated<<"\n";}
            for(const auto &candidate:nodes){
                double v=actual_side(candidate.arr);
                if((int)best.size()==reached && v<best_side){best=candidate.arr;best_side=v;}
                if(milestones[reached].empty()||v<actual_side(milestones[reached]))milestones[reached]=candidate.arr;
            }
        }
        counts[reached]++;
        for(int i=0;i<min(4,(int)nodes.size());i++)elite.push_back(nodes[i].arr);
        if(reached==n){successes++;if(successes>=3)break;}
    }
    cout<<setprecision(17)<<"{\"n\":"<<n<<",\"L\":"<<L<<",\"kind\":"<<kind<<",\"trials\":"<<trials<<",\"beam\":"<<B<<",\"four\":"<<!corner<<",\"suspension\":"<<suspension<<",\"seed\":"<<strtoull(argv[4],0,10)<<",\"generated\":"<<generated<<",\"successes\":"<<successes<<",\"outcomes\":[";
    bool sep=false;for(int i=0;i<=n;i++)if(counts[i]){if(sep)cout<<",";sep=true;cout<<"["<<i<<","<<counts[i]<<"]";}cout<<"],\"layout\":[";
    sep=false;for(auto t:best){if(sep)cout<<",";sep=true;cout<<"["<<t.p.x<<","<<t.p.y<<","<<angles[t.a]<<"]";}cout<<"],\"prefixes\":[";
    sep=false;for(int j=3;j<=n;j++)if(!milestones[j].empty()){if(sep)cout<<",";sep=true;cout<<"[";bool ss=false;for(auto t:milestones[j]){if(ss)cout<<",";ss=true;cout<<"["<<t.p.x<<","<<t.p.y<<","<<angles[t.a]<<"]";}cout<<"]";}cout<<"],\"elite\":[";
    sort(elite.begin(),elite.end(),[](auto &a,auto &b){if(a.size()!=b.size())return a.size()>b.size();return actual_side(a)<actual_side(b);});
    sep=false;unordered_set<uint64_t> seen;
    for(const auto &q:elite){
        if(elite.size()&&q.size()+1<best.size())break;
        if(!seen.insert(signature(q,L)).second)continue;
        if(seen.size()>24) break;
        if(sep)cout<<",";sep=true;cout<<"[";bool ss=false;
        for(auto t:q){if(ss)cout<<",";ss=true;cout<<"["<<t.p.x<<","<<t.p.y<<","<<angles[t.a]<<"]";}cout<<"]";
    }
    cout<<"]}\n";
}
