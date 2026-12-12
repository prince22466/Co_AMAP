#define main coarse_main
#include "scan.cpp"
#undef main
void close(const vector<P>& P0,double L,double lo,double hi,int goal,Stats &st,Hit &best){
 double mid=(lo+hi)*.5;
 auto b=eval(P0,L,mid,(hi-lo)*.5);++st.nodes;
 if(b.n<goal)return;
 if(hi-lo<PI/(180.*524288.)||st.nodes>12000){
  ++st.unresolved;st.max_upper=max(st.max_upper,b.n);
  auto c=eval(P0,L,mid,0.);
  if(c.n>best.n)best=c;
  return;
 }
 close(P0,L,lo,mid,goal,st,best);
 close(P0,L,mid,hi,goal,st,best);
}
int main(int argc,char **argv){
 if(argc<2)return 2;
 ifstream in(argv[1]);int G;in>>G;
 cout<<setprecision(17);
 for(int j=0;j<G;j++){
  int label,n;in>>label>>n;vector<P>P0(n);for(auto&p:P0)in>>p.x>>p.y>>p.a;
  Stats st;Hit best;
  // Only process previously unresolved angle families; no extra fixed-angle
  // grid sweep. A complete covering of angle arcs is the certificate.
  for(int k=0;k<90;k++)close(P0,7.99995,k*(PI/180),(k+1)*(PI/180),56,st,best);
  cout<<label<<' '<<st.nodes<<' '<<st.unresolved<<' '<<st.max_upper<<' '<<best.n<<' '<<best.x<<' '<<best.y<<' '<<best.t<<'\n';
  if(j%40==0)cerr<<"refine "<<j<<'/'<<G<<'\n';
 }
}
