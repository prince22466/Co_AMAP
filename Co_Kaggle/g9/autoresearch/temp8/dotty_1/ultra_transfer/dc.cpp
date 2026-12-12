#include <bits/stdc++.h>
using namespace std;
struct P {double x=0,y=0,z=0; P operator+(P b)const{return {x+b.x,y+b.y,z+b.z};}P operator-(P b)const{return {x-b.x,y-b.y,z-b.z};}P operator*(double s)const{return{x*s,y*s,z*s};}};
struct Branch {double sup,ax[4],ay[4];};
int main(int argc,char**argv){
 if(argc<9){cerr<<"n L seeds iter beta angular_weight seed0 out_prefix [alternating_projection_0or1]";return 1;}
 int n=stoi(argv[1]),seeds=stoi(argv[3]),iter=stoi(argv[4]),seed0=stoi(argv[7]),ap=argc>9?stoi(argv[9]):0;
 int fixed=argc>10?stoi(argv[10]):-1, initK=argc>11?stoi(argv[11]):1;
 double L=stod(argv[2]),beta=stod(argv[5]),aw=stod(argv[6]);string prefix=argv[8];
 double theta[2]={0,M_PI/4},z[2]={aw,-aw},w[2]={.5,sqrt(.5)};Branch br[2][2];
 for(int a:{0,1})for(int b:{0,1}){
   auto &t=br[a][b];t.sup=.5*(1+abs(cos(theta[a]-theta[b]))+abs(sin(theta[a]-theta[b])));
   for(int k=0;k<4;k++){double g=theta[k<2?a:b]+(k%2?M_PI/2:0);t.ax[k]=cos(g);t.ay[k]=sin(g);}
 }
 auto sat=[&](P x,P y,int a,int b,double &px,double &py){
   auto &t=br[a][b];double dx=y.x-x.x,dy=y.y-x.y; int sel=0;double best=0;
   for(int k=0;k<4;k++){double q=dx*t.ax[k]+dy*t.ay[k];if(abs(q)>abs(best)){best=q;sel=k;}}
   double p=max(0.,t.sup-abs(best));double s=copysign(.5*p,best);px=s*t.ax[sel];py=s*t.ay[sel];return p;
 };
 cout<<setprecision(16);
 for(int s=seed0;s<seed0+seeds;s++){
  mt19937_64 rng(s);uniform_real_distribution<double>u(0,1);
  vector<P>X(n*n),A(n*n),H(n),C(n),bestc;double bestgap=1e9,bestside=1e20; int bestat=-1; size_t checked=0;
  for(int i=0;i<n;i++){P p{.5+u(rng)*(L-1),.5+u(rng)*(L-1),aw*(2*u(rng)-1)};if(i>0 && initK>1){double best=-1;P keep=p;for(int z=0;z<initK;z++){P trial=z==0?p:P{.5+u(rng)*(L-1),.5+u(rng)*(L-1),p.z};double d=DBL_MAX;for(int h=0;h<i;h++){P prev=X[h*n+h];d=min(d,pow(trial.x-prev.x,2)+pow(trial.y-prev.y,2));}if(d>best){best=d;keep=trial;}}p=keep;}for(int j=0;j<n;j++)X[i*n+j]=p;}
  for(int t=0;t<iter;t++){
   for(int i=0;i<n;i++){
    int e=i*n+i;auto x=X[e];P opt;double vbest=DBL_MAX;
    for(int a:{0,1}){if(fixed>=0 && a!=(i<fixed))continue;P p{clamp(x.x,w[a],L-w[a]),clamp(x.y,w[a],L-w[a]),z[a]},d=x-p;double v=d.x*d.x+d.y*d.y+d.z*d.z;if(v<vbest){vbest=v;opt=p;}}
    A[e]=opt;
    for(int j=i+1;j<n;j++){auto x=X[i*n+j],y=X[j*n+i];P bx,by;vbest=DBL_MAX;
     for(int a:{0,1})for(int b:{0,1}){if(fixed>=0 && (a!=(i<fixed)||b!=(j<fixed)))continue;double dz=x.z-z[a],ez=y.z-z[b],v=dz*dz+ez*ez;if(v>=vbest)continue;double px,py,p=sat(x,y,a,b,px,py);v+=.5*p*p;if(v<vbest){vbest=v;bx={x.x-px,x.y-py,z[a]};by={y.x+px,y.y+py,z[b]};}}
     A[i*n+j]=bx;A[j*n+i]=by;
    }
   }
   for(int i=0;i<n;i++){P h{},c{};for(int j=0;j<n;j++){int k=i*n+j;c=c+A[k];h=h+(A[k]*2-X[k]);}C[i]=c*(1./n);H[i]=h*(1./n);}
   if(t%10==0||t==iter-1){
    checked++;double xmin=1e10,ymin=xmin,xmax=-xmin,ymax=-xmin,scale=1.;
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
     int a=C[i].z<0,b=C[j].z<0;auto &q=br[a][b];double v=0;
     for(int k=0;k<4;k++)v=max(v,abs((C[j].x-C[i].x)*q.ax[k]+(C[j].y-C[i].y)*q.ay[k]));scale=max(scale,(q.sup+1e-8)/max(v,1e-14));
    }
    for(int i=0;i<n;i++){int a=C[i].z<0; xmin=min(xmin,scale*C[i].x-w[a]);xmax=max(xmax,scale*C[i].x+w[a]);ymin=min(ymin,scale*C[i].y-w[a]);ymax=max(ymax,scale*C[i].y+w[a]);}
    double side=max(xmax-xmin,ymax-ymin);
    if(side<bestside){bestside=side;bestgap=scale-1;bestat=t;bestc=C;for(auto &p:bestc){p.x=scale*p.x-xmin+1e-8;p.y=scale*p.y-ymin+1e-8;p.z=theta[p.z<0];}}
    if(bestside<L+1e-8)break;
   }
   for(int i=0;i<n;i++)for(int j=0;j<n;j++){int k=i*n+j;if(ap)X[k]=C[i];else X[k]=X[k]+(H[i]-A[k])*beta;}
  }
  string f=prefix+"_"+to_string(s)+".txt";ofstream out(f); out<<setprecision(17);for(P p:bestc)out<<p.x<<" "<<p.y<<" "<<p.z<<"\n";
  cout<<s<<" "<<bestside<<" "<<bestat<<" "<<bestgap<<" "<<checked<<"\n";
 }
}
