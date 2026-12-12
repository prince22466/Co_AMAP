// Record all shared trajectory snapshots; search arms differ only at archive selection.
#define main archived_pressure_main
#include "pressure_replica.cpp"
#undef main
int main(int argc,char**argv){
  if(argc!=6)return 2;
  int n=stoi(argv[1]);double gate=stod(argv[2]);int seed=stoi(argv[3]),steps=stoi(argv[4]);string dst=argv[5];
  RNG star(845231+341*seed+n);
  array<RNG,R> r;
  array<State,R> q;
  auto base=init(n,seed,star);
  for(int j=0;j<R;j++){ r[j]=RNG(9765231+74451*seed+7919*j);q[j]={base,energy(base,gate+E[j]),j}; }
  ofstream o(dst);o<<setprecision(17);
  for(int step=1;step<=steps;step++){
    for(int j=0;j<R;j++){
      double L=gate+E[j],b=B[j];double mag=(.030+.011*j)/L,tmag=.075+j*.022;
      for(int k=0;k<n+2;k++){
        vector<Pose> p=q[j].p;
        if(k<n){
          int a=(int)(uni(r[j])*n);
          p[a].x+=mag*gaussian(r[j]);p[a].y+=mag*gaussian(r[j]);p[a].t=wrap(p[a].t+tmag*gaussian(r[j]));
        }else{
          bool X=(uni(r[j])<.5);
          double f=uni(r[j])<.6?1.:2., ph=2.*PI*uni(r[j]);
          double a=(.043+.018*j)*gaussian(r[j]);
          for(auto & w:p){
            double z=f*2*PI*(X?w.y:w.x)+ph;
            if(X)w.x+=a*sin(z)/L;else w.y+=a*sin(z)/L;
            w.t=wrap(w.t+(.72*a)*cos(z));
          }
        }
        double f=energy(p,L);
        if(yes(b*(q[j].f-f),r[j])){q[j].p.swap(p);q[j].f=f;}
      }
    }
    if(step%8==0||step==steps)for(int j=0;j<R;j++){
      uint64_t id;double z=energy(q[j].p,gate,&id);
      o<<z<<" "<<id<<" "<<j<<" "<<step<<"\n";
      for(auto p:q[j].p)o<<p.x<<" "<<p.y<<" "<<p.t<<"\n";
    }
  }
  return 0;
}
