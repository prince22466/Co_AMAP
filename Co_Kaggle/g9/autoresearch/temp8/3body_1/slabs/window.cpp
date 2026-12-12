#define main reused_crop_main
#include "crop_scan.cpp"
#undef main
#include <iomanip>

// The existing verified rectangle tree chooses the window placement. Unlike
// the adjacent-count sweep, target sizes here are preselected by score gap.
int main() {
    std::ios::sync_with_stdio(false);
    int m,nq;
    while(std::cin>>m>>nq) {
        Layout g;
        g.rect.resize(m);
        for(auto &r:g.rect) std::cin>>r.l>>r.r>>r.b>>r.t;
        g.index();
        for(int i=0;i<nq;++i) {
            double length;
            int n;
            std::cin>>n>>length;
            auto hit=g.fit(length,n);
            std::cout<<n<<' '<<hit.count<<' '<<std::setprecision(17)<<hit.x<<' '<<hit.y<<'\n';
        }
    }
    return 0;
}
