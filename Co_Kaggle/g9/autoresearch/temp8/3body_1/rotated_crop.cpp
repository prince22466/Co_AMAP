#define main axis_crop_main
#include "crop_scan.cpp"
#undef main
#include <iomanip>

// Isolate window placement from rotation: for each sampled rotation, the
// existing scanner optimizes window placement exactly at that box size.
int main() {
    std::ios::sync_with_stdio(false);
    int m,n;
    double incumbent, frontier;
    while (std::cin>>m>>n>>incumbent>>frontier) {
        std::vector<std::array<double,3>> p(m);
        for(auto& q:p) std::cin>>q[0]>>q[1]>>q[2];
        double best=incumbent;
        int full=0, half=0, max_count=0;
        double best_angle=0;
        std::vector<int> best_ids;
        for(int i=-100;i<=100;++i) {
            double theta=i*0.001;
            Layout layout;
            double c=std::cos(theta),s=std::sin(theta);
            for(auto q:p) {
                double x=c*q[0]-s*q[1],y=s*q[0]+c*q[1];
                double h=(std::abs(std::cos(q[2]+theta))+std::abs(std::sin(q[2]+theta)))*0.5;
                layout.rect.push_back({x-h,x+h,y-h,y+h});
            }
            layout.index();
            double margin=1e-8, hi=best-margin;
            auto at=layout.fit(incumbent-margin,n);
            max_count=std::max(max_count,at.count);
            if(at.count<n) continue;
            if(layout.fit(frontier-margin,n).count>=n) ++full;
            if(layout.fit((frontier+incumbent)*0.5-margin,n).count>=n) ++half;
            if(layout.fit(hi,n).count<n) continue;
            double lo=std::sqrt(n);
            for(int j=0;j<23;++j) {
                double mid=(lo+hi)*0.5;
                if(layout.fit(mid,n).count>=n) hi=mid; else lo=mid;
            }
            auto q=layout.fit(hi+1e-9,n);
            std::vector<int> ids;
            for(int j=0;j<m&&(int)ids.size()<n;++j) {
                auto p=layout.rect[j];
                if(p.l>=q.x-1e-10 && p.b>=q.y-1e-10 && p.r<=q.x+hi+2e-9 && p.t<=q.y+hi+2e-9)
                    ids.push_back(j);
            }
            if((int)ids.size()==n) { best=hi; best_angle=theta; best_ids=std::move(ids); }
        }
        std::cout<<n<<' '<<m<<' '<<max_count<<' '<<full<<' '<<half<<' '<<std::setprecision(17)<<best<<' '<<best_angle;
        for(auto id:best_ids) std::cout<<' '<<id;
        std::cout<<'\n';
    }
}
