#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
struct R{double xl,xh,yl,yh;};
int main(){
 int m; double L,t; std::cout<<std::setprecision(17);
 while(std::cin>>m>>L>>t){
  std::vector<R> r(m); std::vector<double> ys, xs;
  double c=std::cos(t),s=std::sin(t),guard=1e-8;
  for(int i=0;i<m;i++){
   double a,b,q; if(!(std::cin>>a>>b>>q))return 2;
   double x=c*a-s*b,y=s*a+c*b;
   double h=(std::abs(std::cos(q+t))+std::abs(std::sin(q+t)))*.5+guard;
   r[i]={x+h-L,x-h,y+h-L,y-h}; xs.push_back(r[i].xl);ys.push_back(r[i].yl);
  }
  std::sort(ys.begin(),ys.end());
  std::vector<int> st(m),fn(m);
  for(int i=0;i<m;i++){
   st[i]=int(std::lower_bound(ys.begin(),ys.end(),r[i].yl)-ys.begin());
   fn[i]=int(std::upper_bound(ys.begin(),ys.end(),r[i].yh)-ys.begin());
  }
  int best=-1;double bx=0,by=0;std::vector<int> diff(m+1);
  // There is always a maximizer at a pair of lower rectangle endpoints.
  // Lower endpoints are closed for the guarded crop; exact parsing is separate.
  for(double x:xs){
   std::fill(diff.begin(),diff.end(),0);
   for(int i=0;i<m;i++)if(r[i].xl<=x&&x<=r[i].xh){
    diff[st[i]]++;diff[fn[i]]--;
   }
   for(int j=0,v=0;j<m;j++)if((v+=diff[j])>best){best=v;bx=x;by=ys[j];}
  }
  std::cout<<best<<" "<<bx<<" "<<by<<"\n";
 }
}
