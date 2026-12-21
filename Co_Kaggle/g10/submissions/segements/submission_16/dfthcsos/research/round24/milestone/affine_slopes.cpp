// Exact one-bit affine-bank lower bound, for fixed local FeMoCo angle words.
// Input: number of batches, followed by 4096 low/high uint64 halves per batch.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <iomanip>
#include <cassert>

struct Pair {
    uint64_t lo, hi;
    bool operator<(const Pair& o) const { return hi==o.hi ? lo<o.lo : hi<o.hi; }
    bool operator==(const Pair& o) const { return lo==o.lo && hi==o.hi; }
    Pair operator^(const Pair& o) const { return {lo^o.lo,hi^o.hi}; }
};

int main() {
    constexpr unsigned N=4096;
    unsigned B;
    std::ios_base::sync_with_stdio(false);
    if (!(std::cin >> B)) return 2;
    // Control batches remain separate, but the optimistic lower permits
    // choosing a different best affine cut direction for each.
    std::vector<unsigned> all_best;
    std::cout << '[';
    for (unsigned k=0;k<B;++k) {
        std::vector<Pair> f(N), y(N/2);
        // Keep decimal, as Python's uint64 printer emits decimal traffic.
        for (auto& v:f) {
            if (!(std::cin >> v.lo >> v.hi)) return 3;
        }
        unsigned peak=0, best_dir=0, ties=0, hist[2049]={}, peak_nonzero_cross_pad=0;
        for (unsigned v=1;v<N;++v) {
            unsigned l=v&-v, i=0;
            for (unsigned x=0;x<N;++x) if (!(x&l)) y[i++]=f[x]^f[x^v];
            assert(i==N/2);
            std::sort(y.begin(),y.end());
            unsigned best=1,count=1;
            for (unsigned j=1;j<N/2;++j) {
                if (y[j]==y[j-1]) best=std::max(best,++count);
                else count=1;
                if (v>=128 && (y[j].lo||y[j].hi))
                    peak_nonzero_cross_pad=std::max(peak_nonzero_cross_pad,count);
            }
            ++hist[best];
            if (best>peak) peak=best,best_dir=v,ties=1;
            else if (best==peak) ++ties;
        }
        if (k) std::cout << ',';
        std::cout << "{\"batch\":" << k << ",\"max_same_slopes\":" << peak
                  << ",\"best_direction\":" << best_dir << ",\"ties\":" << ties
                  << ",\"required_rank_T\":" << N/2-peak
                  << ",\"max_nonzero_slope_multiplicity_v_ge_128\":" << peak_nonzero_cross_pad << ",\"counts_by_max\":[";
        bool comma=false;
        for (unsigned i=1;i<=N/2;++i) if (hist[i]) {
            if (comma) std::cout << ',';
            std::cout << '[' << i << ',' << hist[i] << ']';
            comma=true;
        }
        std::cout << "]}";
    }
    std::cout << "]\n";
}
