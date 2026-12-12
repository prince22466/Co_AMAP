#define main transverse_shelves_main
#include "wedge.cpp"
#undef main
bool separated(Pick p,Pick q){
 double dx=q.a.x-p.a.x,dy=q.y-p.y;
 for(auto [nx,ny]:vector<pair<double,double>>{{p.a.c,p.a.s},{-p.a.s,p.a.c},{q.a.c,q.a.s},{-q.a.s,q.a.c}}){
  if(abs(dx*nx+dy*ny)>=h(p.a,nx,ny)+h(q.a,nx,ny)+.8*G)return true;
 }
 return false;
}
Ans rail(double L,double a,double b){
 struct Cap{Row p;double upper;};
 vector<Cap> R;
 int bound=int(floor(a>=0?L*(a+.5*b*L)+2:max(0.,a+b*L)*max(0.,L+a/b)/2+2));
 if(bound<=0)return{0,{}};
 double beta=atan(b);
 for(int m=1;m<=ceil(L);m++){
  vector<double> A{0.,beta,-beta,.72*beta,-.72*beta,1.25*beta,-1.25*beta};
  if(m>L){double l=m+(m-1)*G;double t=atan2(1.,l)+acos((L-5*G)/hypot(l,1.));A.push_back(t);A.push_back(-t);}
  for(double t:A){
   Row p{m,t,0.,0.,0.,0.,cos(t),sin(t),(m+(m-1)*G)/2};
   p.hx=h(p,1,0);p.hy=h(p,0,1);p.y0=p.hy+G;
   if(2*(p.hx+G)>L)continue;
   for(double f:{.31,.68,1.}){
    p.x=p.hx+G+f*(L-2*(p.hx+G));
    double hi=min(L-p.hy-G,a+b*p.x-h(p,-b,1)-G);
    if(p.y0<=hi)R.push_back({p,hi});
   }
  }
 }
 int M=R.size();if(!M)return{0,{}};
 vector<double>D(M*M);for(int j=0;j<M;j++)for(int i=0;i<M;i++)D[j*M+i]=dy(R[i].p,R[j].p);
 vector<double>Y((bound+1)*M,INF);vector<int>Prev((bound+1)*M,-2);
 for(int n=1;n<=bound;n++)for(int j=0;j<M;j++){
  const Row &r=R[j].p;if(r.m>n)continue;
  double y=INF;int p=-1;
  if(r.m==n)y=r.y0;
  else{
   const double *U=&Y[(n-r.m)*M],*H=&D[j*M];
   for(int i=0;i<M;i++)if(U[i]+H[i]<y){y=U[i]+H[i];p=i;}
   y=max(r.y0,y);
  }
  if(y<=R[j].upper){Y[n*M+j]=y;Prev[n*M+j]=p;}
 }
 int cap=0;
 for(int n=bound;n>0;n--)for(int j=0;j<M;j++)if(Y[n*M+j]<INF*.5){
  if(!cap)cap=n;
  vector<Pick> Q;int z=n,u=j;
  while(z){int v=Prev[z*M+u];Q.push_back({R[u].p,Y[z*M+u]});z-=R[u].p.m;u=v;}
  reverse(Q.begin(),Q.end());
  bool good=true;
  // Recover an exact rectangle-separation lower, not a readout of the
  // pair-relaxed state. A bad arc path can only be delayed in its sweep
  // coordinate, with all long-coordinate latches kept unchanged.
  for(int i=0;i<(int)Q.size()&&good;i++){
   if(i)Q[i].y=max(Q[i].y,Q[i-1].y+G);
   double hi=min(L-Q[i].a.hy-G,a+b*Q[i].a.x-h(Q[i].a,-b,1)-G);
   for(int pass=0;pass<2;pass++){
    for(int k=0;k<i;k++)if(!separated(Q[k],Q[i]))
     Q[i].y=max(Q[i].y,Q[k].y+dy(Q[k].a,Q[i].a));
    if(Q[i].y>hi)break;
   }
   if(Q[i].y>hi)good=false;
   for(int k=0;k<i;k++)if(!separated(Q[k],Q[i]))good=false;
  }
  if(good){
   for(auto &r:Q){swap(r.a.x,r.y);r.a.t=pi/2-r.a.t;}
   return {cap,Q};
  }
 }
 return {cap,{}};
}
int main(int argc,char**argv){
 ofstream J(argv[1]);J<<setprecision(16);
 double L,beta,x0,f,a,d;int q,k;
 while(cin>>L>>k>>q>>f>>beta>>x0>>a>>d){
  Ans U=rail(L,a,tan(beta)),V=rail(L,d,tan(beta));
  J<<"{\"L\":"<<L<<",\"k\":"<<k<<",\"q\":"<<q<<",\"f\":"<<f
   <<",\"beta\":"<<beta<<",\"x0\":"<<x0<<",\"a\":["<<a<<","<<d<<"],\"left_upper\":"<<U.upper
   <<",\"right_upper\":"<<V.upper<<",\"left\":";put(J,U.shape);J<<",\"right\":";put(J,V.shape);J<<"}\n";J.flush();
  cout<<"rail "<<L<<" "<<q<<" "<<f<<" "<<q*k+len(U.shape)+len(V.shape)<<" "<<q*k+U.upper+V.upper<<endl;
 }
}
