#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

// Maximum number of whole squares contained in an axis-aligned window.
// Candidate lower y coordinates are square bottoms; each active square votes
// for all lower-y values for which it fits. Sweep x by lower left events.
struct Tree {
    int n;
    std::vector<int> m, add, arg;
    explicit Tree(int size) : n(size), m(4*size), add(4*size), arg(4*size) { init(1,0,n); }
    void init(int i,int l,int r) {
        arg[i]=l;
        if(r-l>1) { int h=(l+r)/2; init(2*i,l,h); init(2*i+1,h,r); }
    }
    void update(int i,int l,int r,int a,int b,int d) {
        if(b<=l||r<=a) return;
        if(a<=l&&r<=b) { add[i]+=d; m[i]+=d; return; }
        int h=(l+r)/2;
        update(2*i,l,h,a,b,d); update(2*i+1,h,r,a,b,d);
        int j=m[2*i]>=m[2*i+1]?2*i:2*i+1;
        m[i]=add[i]+m[j]; arg[i]=arg[j];
    }
    void update(int a,int b,int d) { if(a<b) update(1,0,n,a,b,d); }
};
struct Rect { double l,r,b,t; };
struct Result { int count=0; double x=0,y=0; };
struct Layout {
    std::vector<Rect> rect;
    std::vector<int> by_left,by_right;
    std::vector<double> bottoms;
    void index() {
        int n=rect.size();
        by_left.resize(n); by_right.resize(n);
        std::iota(by_left.begin(),by_left.end(),0);
        std::iota(by_right.begin(),by_right.end(),0);
        std::sort(by_left.begin(),by_left.end(),[&](int a,int b){return rect[a].l<rect[b].l;});
        std::sort(by_right.begin(),by_right.end(),[&](int a,int b){return rect[a].r<rect[b].r;});
        for(auto q:rect) bottoms.push_back(q.b);
        std::sort(bottoms.begin(),bottoms.end());
        bottoms.erase(std::unique(bottoms.begin(),bottoms.end()),bottoms.end());
    }
    Result fit(double side,int goal) const {
        int n=rect.size(), j=0;
        Tree tree(bottoms.size());
        std::vector<std::array<int,2>> intervals(n);
        for(int i=0;i<n;++i) {
            auto q=rect[i];
            intervals[i]={(int)(std::lower_bound(bottoms.begin(),bottoms.end(),q.t-side)-bottoms.begin()),
                          (int)(std::upper_bound(bottoms.begin(),bottoms.end(),q.b)-bottoms.begin())};
        }
        Result best;
        for(int k:by_left) {
            double x=rect[k].l;
            while(j<n&&rect[by_right[j]].r<=x+side) {
                int i=by_right[j++];
                if(rect[i].l>=x) tree.update(intervals[i][0],intervals[i][1],1);
            }
            if(tree.m[1]>best.count) best={tree.m[1],x,bottoms[tree.arg[1]]};
            if(best.count>=goal) return best;
            if(rect[k].r<=x+side) tree.update(intervals[k][0],intervals[k][1],-1);
        }
        return best;
    }
};
int main(int argc,char** argv) {
    std::ios::sync_with_stdio(false);
    int window=argc>1?std::stoi(argv[1]):64; // Number of adjacent sizes to try per donor.
    std::vector<double> bound(1001);
    for(int n=1;n<=1000;++n) std::cin>>bound[n];
    int m;
    while(std::cin>>m) {
        Layout layout; layout.rect.resize(m);
        for(auto& q:layout.rect) std::cin>>q.l>>q.r>>q.b>>q.t;
        layout.index();
        for(int n=std::max(2,m-window);n<m;++n) {
            double hi=bound[n]-1e-8, lo=std::sqrt(n);
            if(hi<=lo || layout.fit(hi,n).count<n) continue;
            for(int j=0;j<20;++j) {
                double mid=(lo+hi)/2;
                if(layout.fit(mid,n).count>=n) hi=mid; else lo=mid;
            }
            auto q=layout.fit(hi+1e-9,n);
            std::vector<int> ids;
            for(int i=0;i<m;++i) {
                auto p=layout.rect[i];
                if(p.l>=q.x-1e-10&&p.b>=q.y-1e-10&&p.r<=q.x+hi+2e-9&&p.t<=q.y+hi+2e-9) ids.push_back(i);
            }
            if((int)ids.size()<n) continue;
            std::cout<<m<<' '<<n;
            for(int j=0;j<n;++j) std::cout<<' '<<ids[j];
            std::cout<<'\n';
        }
    }
}
