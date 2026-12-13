#define main winding_original_main
#include "winding.cpp"
#undef main
int main(int argc,char **argv){
 ofstream out(argv[1]);out<<setprecision(17);
 constexpr int n=1600;
 constexpr double L[2]={13.999999,13.992};
 for(int h=0;h<2;h++)for(auto [d,e]:vector<pair<double,double>>{{.025,.02},{.06,.06},{.1,.08}}){
  double sigma=(1.-2.*sqrt(2.)*d)/(cos(e)+sin(e));
  vector<Reg> v(n);vector<vector<int>> p(n);
 #pragma omp parallel for schedule(dynamic,4) num_threads(2)
  for(int j=0;j<n;j++){
    auto u=gen(j,h,0,L[h]);
    auto &q=u.q;vector<bitset<348>> E(q.size());
    for(size_t i=0;i<q.size();i++)for(size_t k=0;k<i;k++){
     const auto&a=q[i];const auto&b=q[k];
     double r=.5*(1+abs(a.c*b.c+a.s*b.s)+abs(a.c*b.s-a.s*b.c));
     if(deficit(a,b)>(1-sigma)*r+GUARD){E[i].set(k);E[k].set(i);}
    }
    int best=INT_MAX;
    for(int k=0;k<4;k++){
      auto C=clique_cover(E,k);int m=1+*max_element(C.begin(),C.end());if(m<best){p[j]=move(C);best=m;}
    }
    v[j]=move(u);
  }
  int top=-1,mx=-1;map<int,int> hist;
  for(int j=0;j<n;j++){int z=1+*max_element(p[j].begin(),p[j].end());hist[z]++;if(z>mx){top=j;mx=z;}}
  auto &v0=v[top];
  out<<L[h]<<" "<<d<<" "<<e<<" "<<sigma<<" "<<mx<<" "<<top<<" "<<v0.q.size()<<"\n";
  for(auto [k,count]:hist)out<<k<<":"<<count<<" ";out<<"\n";
  for(size_t i=0;i<v0.q.size();i++){auto a=v0.q[i];out<<a.x<<" "<<a.y<<" "<<a.a<<" "<<p[top][i]<<"\n";}
 }
 return 0;
}
