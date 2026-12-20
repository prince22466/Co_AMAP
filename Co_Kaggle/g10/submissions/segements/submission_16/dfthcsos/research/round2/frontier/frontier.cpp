#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

// Reimplements the stated SpinFreeData_V1 cost model for a finite
// physics/geometry diagnostic. Exact resource cross-check is in geometry.py.
// This is not a verifier or a synthesis circuit.
struct Qrom { int k, cost; };
int divup(int x, int d) { return (x + d - 1) / d; }
int lg(int x) { return x <= 1 ? 0 : 32 - __builtin_clz(x - 1); }
Qrom qr(int L, int M) {
    double x = std::max(0., .5*std::log2(static_cast<double>(L)/M));
    int a = int(std::floor(x)), b = int(std::ceil(x));
    auto objective = [=](int k) { return L / double(1<<k) + M * ((1<<k) - 1); };
    int k = objective(a) <= objective(b) ? a : b;
    return {k,divup(L,1<<k)+M*((1<<k)-1)};
}
struct Costs { int t, persist, temp; };
Costs costs(int R, int B, int C, int bits) {
    int RC=R*C, X=76+RC, logX=lg(X), b1=logX+10, b2=lg(B)+11;
    auto qo=qr(X,b1), qi=qr(X,1), qi_small=qr(RC,B+1);
    int to=8*logX + qo.cost + qi.cost + 2*b1 + 1;
    int k=qr(RC*B,b2).k;
    while(k >= 0 && lg(RC*divup(B,1<<k))+((1<<k)-1)*b2 >= bits*75) --k;
    if(k<0) return {0,0,0};
    int kt=k;
    while ((1<<kt) > B) --kt;
    auto ti=RC*divup(B+1,1<<kt)+(1<<kt)*b2+qi_small.cost+(B+1)+76+b2+8*lg(B+1);
    auto tempO=(logX-qo.k)+(1<<qo.k)*b1+std::max(0,logX-2);
    auto tempI=lg(RC*divup(B+1,1<<k))+((1<<k)-1)*b2+std::max(0,lg(B+1)-2);
    auto persist=2*logX+22 + lg(B+1)+b2+10+lg(R)+4;
    return {to+ti+150*(2*bits-1),persist,std::max(tempO,tempI)};
}
double at(const std::vector<double>& x,int rank) { return x.at(std::min<int>(rank,x.size()-1)); }

struct Result {
    double proxy_cost;
    int r,b,c,bits,j,rows,t,q;
    double budget,anti,sym;
    bool operator<(const Result&other)const{
        return std::tie(proxy_cost,rows,r,b,c,j)<std::tie(other.proxy_cost,other.rows,other.r,other.b,other.c,other.j);
    }
};
int main(int argc,char **argv){
    if(argc!=2){std::cerr<<"usage: frontier tails.txt\n";return 1;}
    std::ifstream input(argv[1]);
    std::vector<double> m(2927), a(2851), s(2927);
    for(double &x:m) if(!(input>>x))return 2;
    for(double &x:a) if(!(input>>x))return 2;
    for(double &x:s) if(!(input>>x))return 2;
    constexpr int Rcap=160, Bcap=64, Ccap=80;
    const double lambda=std::sqrt(559.1324731485038*3.914898), ceiling=3355599588.3155375/30.;
    for(int bits:{5,6,7,8,9,10,11,12})
      for(int m_req:{290,300,320,350}){
        std::cout << std::setprecision(13);
        std::map<std::tuple<int,double>,std::vector<Result>> top;
        for(int R=1;R<=Rcap;R++)for(int B=10;B<=Bcap;B++){
            auto anti=at(a,R*B*(B-1)/2);
            auto sym=at(s,R*B*(B+1)/2);
            if(std::hypot(anti,sym) > .020 || R*B<m_req) continue;
            const int rows=76+R*B, n_addr=lg(rows);
            const int cmin=divup(m_req,R);
            for (int C=cmin; C<=Ccap;++C) {
                auto [T,p,temp]=costs(R,B,C,bits);
                if(T == 0) continue;
                if((p+temp+3*bits)*T*lambda > ceiling) continue;
                for(int J : {3,5,8,10}){
                    if (n_addr + bits*J > 128) continue;
                    const int Q=p+temp+J*bits;
                    const double budget=ceiling/(lambda*Q)-T;
                    for(double rate:{0.,4.,5.283019,7.,10.}){
                        // This rate is a sensitivity scenario, not circuit
                        // lower bound or prediction in bytes. Use J5 b7 for
                        // comparison with the external loader's actual rate.
                        const double proxy=lambda*Q*(T+rate*rows);
                        auto &v=top[{J,rate}];
                        auto x=Result{proxy,R,B,C,bits,J,rows,T,Q,budget,anti,sym};
                        if(v.empty()||x<v.back()){
                            v.push_back(x);std::sort(v.begin(),v.end());
                            if(v.size()>4)v.pop_back();
                        } else if(v.size()<4){
                            v.push_back(x);std::sort(v.begin(),v.end());
                        }
                    }
                }
            }
        }
        for(const auto &[key,list]:top)
          for(const auto &x:list)
            std::cout<<m_req<<' '<<std::get<1>(key)<<' '<<x.bits<<' '<<x.j<<' '<<x.r<<' '<<x.b<<' '<<x.c<<' '<<x.rows<<' '
                     <<x.t<<' '<<x.q<<' '<<x.budget<<' '<<x.proxy_cost<<' '<<x.anti<<' '<<x.sym<<'\n';
      }
}
