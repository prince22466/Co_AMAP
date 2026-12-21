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
int main(int argc, char **argv){
    if(argc != 5){std::cerr<<"usage: geometry tails.txt Rmax Bmax Cmax\n"; return 1;}
    std::ifstream input(argv[1]);
    std::vector<double> m(2927), a(2851), s(2927);
    for(double &x:m) if(!(input>>x))return 2;
    for(double &x:a) if(!(input>>x))return 2;
    for(double &x:s) if(!(input>>x))return 2;
    auto Rmax=std::atoi(argv[2]), Bmax=std::atoi(argv[3]), Cmax=std::atoi(argv[4]);
    constexpr double eps=.020;
    const double TQ=3355599588.3155375/30./std::sqrt(559.1324731485038*3.914898);
    // For each beta/batch report a best screen, and best unary reference for
    // this integer box. Zero oracle is optimistic; unary is a design estimate,
    // not a lower bound. Union of sym/antisym exact lower bounds is stronger:
    // squared residuals in those _orthogonal_ subspaces must sum below eps^2.
    std::cout << "kind bits J R B C rows T_heuristic Q_shared TQ budget_slack_toffoli residual_chemist residual_reshuffle\n";
    for(int bits : {5,6,7,8,9,10,11,12,13,14,16}){
        using Result=std::tuple<long long,int,int,int,int,int,int,double,double,double>;
        std::map<int,Result> best, unary_best, fit_fewest_rows;
        for(int R=1;R<=Rmax;R++)for(int B=2;B<=Bmax;B++){
            auto cap=std::min(B,76);
            auto anti=at(a,R*cap*(cap-1)/2);
            auto sym=at(s,R*cap*(cap+1)/2);
            auto reshuffle=std::hypot(anti,sym);
            if(reshuffle > eps || R*B<290) continue;
            const int rows=76+R*B, n_addr=lg(rows);
            for(int C=divup(290,R);C<=Cmax;C++){
                auto chem=at(m,R*std::min(B,C));
                if(chem > eps) continue;
                auto [T,p,temp]=costs(R,B,C,bits);
                if(T == 0) continue;
                for(int J=1; J<=std::min(75,(128-n_addr)/bits); ++J){
                    if (n_addr + bits*J > 128) continue;
                    const int Q=p+temp+J*bits;
                    const long long product=1LL*T*Q;
                    Result x{product,R,B,C,rows,T,Q,TQ/Q-T,chem,reshuffle};
                    if(!best.count(J)||x<best[J])best[J]=x;
                    // Current examples use nearly complete ordinary QROM.
                    // Estimate QROM pressure as Naddr-2 workspace qubits;
                    // model's much larger preparation temp often dominates.
                    if(n_addr + bits*J + std::max(0,n_addr-1)<=128){
                        long long unary=1LL*(T+2*divup(75,J)*(rows-2))*Q;
                        auto ux=x; std::get<0>(ux)=unary;
                        if(!unary_best.count(J)||ux<unary_best[J])unary_best[J]=ux;
                    }
                    if(product <= TQ && (!fit_fewest_rows.count(J) ||
                        std::tie(rows,product)<std::tie(std::get<4>(fit_fewest_rows[J]),std::get<0>(fit_fewest_rows[J]))))
                        fit_fewest_rows[J]=x;
                }
            }
        }
        auto report=[=](const auto &result,const char *label){
            for(auto& [J,x]:result){
                auto [val,R,B,C,rows,T,Q,slack,chem,reshuffle]=x;
                std::cout << label<<' '<<bits<<' '<<J<<' '<<R<<' '<<B<<' '<<C<<' '<<rows<<' '<<T<<' '<<Q<<' '<<val<<' '
                          <<std::setprecision(12)<<slack<<' '<<chem<<' '<<reshuffle<<'\n';
            }
        };
        report(best,"zero_oracle");report(unary_best,"ordinary_unary_estimate");report(fit_fewest_rows,"minimum_rows_under_zero_oracle_30x");
    }
}
