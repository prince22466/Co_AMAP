"""FeMoCo S21 only: residual, adjacent-window, and tree-window XOR lookups."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas

def rank(xs):
    p = {}
    for z in xs:
        z = int(z)
        while z:
            k = z.bit_length()
            if k not in p:
                p[k] = z
                break
            z ^= p[k]
    return len(p)

def rank_factor(xs):
    # Return independent 35-bit output basis words and, for each input row,
    # its GF(2) coefficient pattern. Validate by independent reconstruction.
    piv = {}
    basis = []
    coeff = []
    for z in xs:
        n = int(z)
        c = 0
        while n:
            k = n.bit_length()
            if k not in piv:
                key = 1 << len(basis)
                basis.append(n)
                piv[k] = (n, key)
            n ^= piv[k][0]
            c ^= piv[k][1]
        coeff.append(c)
    back = np.zeros(len(xs), np.uint64)
    for i, value in enumerate(basis):
        active = np.array([bool(v & (1<<i)) for v in coeff], dtype=bool)
        back[active] ^= np.uint64(value)
    assert np.array_equal(back, xs)
    return back, len(basis)


def transform(v):
    a = v.copy()
    for b in range((len(a)-1).bit_length()):
        w = a.reshape(-1, 2, 1 << b)
        w[:,1] ^= w[:,0]
    return a

def classify(w, k):
    L = 1 << k
    blocks = [w[i:i+L] for i in range(0,len(w),L)]
    H = len(blocks)
    # First H-1 windows are complete. Treat partial final window as a leaf;
    # outside the valid domain fill its residual by zero, modulo its offset.
    partial = len(blocks[-1]) != L
    F = H - int(partial)
    centered = [v ^ v[0] for v in blocks]
    raw = [transform(v) for v in centered[:F]]
    cache = {}
    def edge(a,b):
        if (a,b) not in cache:
            n = min(len(centered[a]),len(centered[b]))
            z = centered[a][:n] ^ centered[b][:n]
            cache[a,b] = rank(z)
        return cache[a,b]
    chain = [(h-1,h) for h in range(1,H)]
    # Kruskal + cheapest full-window parent for last partial leaf.
    dsu = list(range(F))
    def rep(i):
        while i != dsu[i]:
            dsu[i] = dsu[dsu[i]]
            i = dsu[i]
        return i
    tree = []
    for _,a,b in sorted((edge(a,b),a,b) for a,b in combinations(range(F),2)):
        i,j = rep(a),rep(b)
        if i != j:
            tree.append((a,b))
            dsu[j] = i
    if partial and F:
        tree.append(min(((a,F) for a in range(F)),key=lambda ab:edge(*ab)))
    # Full low-ANF cache support: to express all complete windows and their
    # edge differences, the union of active nonlinear low terms in the root
    # plus tree differences equals that in all complete windows. The final
    # valid prefix fixes ANF coefficients at indices < its length as well.
    any_term = np.bitwise_or.reduce(raw,axis=0)
    if partial:
        m = len(centered[-1])
        q = np.zeros(L,np.uint64)
        q[:m] = centered[-1]
        any_term[:m] |= transform(q)[:m]
    low_min = sum(bool(v) and j.bit_count()>1 for j,v in enumerate(any_term))
    # Cheap full-bank constructive upper estimate for each counted network:
    # compute every low/high ANF basis monomial via one clean CCX (parents
    # retained), stream each mixed product, HMR-clean it using its two live
    # control predicates, and HMR-clean bases in reverse. High basis lives on
    # the actually used 0..H-1 prefix with zero unused coefficients.
    low_all = L-1-k
    high_all = sum(j.bit_count()>1 for j in range(H))
    scratch = low_all+high_all+3
    # Value-vector sparse alternatives: preceding-window prediction after
    # modal offset; anchored local affine interpolation. Count actual residual
    # words requiring a nonzero patch before lower-level gate synthesis.
    modal_ex = 0
    affine_ex = 0
    for h,v in enumerate(blocks):
        if h:
            delta = v ^ blocks[h-1][:len(v)]
            _,cnt = np.unique(delta,return_counts=True)
            modal_ex += len(v)-int(cnt.max())
        pred = np.full(len(v),v[0],np.uint64)
        for i in range(k):
            z = 1<<i
            if z < len(v):
                pred[np.arange(len(v)) & z != 0] ^= v[z]^v[0]
        affine_ex += int(np.count_nonzero(v^pred))
    # Retain row 0 constants for each absolute window (direct high-only
    # table). Reconstruct every centered window via the chosen tree; the
    # mixed terms apply output basis words only when the high address
    # selects the descendant subtree and its low coefficient flag is set.
    known = {0: centered[0].copy()}
    adjacency = [[] for _ in blocks]
    for a,b in tree:
        adjacency[a].append(b)
        adjacency[b].append(a)
    stack = [0]
    while stack:
        a = stack.pop()
        for b in adjacency[a]:
            if b in known:
                continue
            n = len(centered[b])
            delta = centered[b] ^ centered[a][:n]
            back, r = rank_factor(delta)
            assert r == edge(min(a,b),max(a,b))
            known[b] = known[a][:n] ^ back
            assert np.array_equal(known[b] ^ blocks[b][0], blocks[b])
            stack.append(b)
    assert len(known) == len(blocks)
    # Dimension bound for an alternative low-function synthesizer before
    # mixed products: fixing the high input recovers all complete windows.
    # Their low-table output span modulo affine functions is required.
    nonlinear = [j for j in range(L) if j.bit_count()>1]
    row_rank_min = rank(sum(int(a[j])<<(35*h) for h,a in enumerate(raw))
                        for j in nonlinear)
    tree_ranks = sum(edge(a,b) for a,b in tree)
    chain_ranks = sum(edge(a,b) for a,b in chain)
    return dict(verified_addresses=len(w),low_nonlinear_rank_bound=row_rank_min,chain_mixed=chain_ranks, tree_mixed=tree_ranks,
                mandatory_low_ANF=low_min, tree_optimistic=tree_ranks+low_min,
                full_bank_cost=tree_ranks+low_all+high_all,
                full_bank_scratch=scratch, modal_residual=modal_ex,
                affine_residual=affine_ex)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate",type=Path,required=True)
    spec=ap.parse_args()
    with np.load(spec.candidate/"submission.npz",allow_pickle=False) as z:
        ds=batch_deltas(z["angle_words"],5)
    assert len(ds)==15
    results=[]
    for d in ds:
        assert d.shape==(1219,5) and np.all(d<128)
        w=sum(d[:,j].astype(np.uint64)<<(7*j) for j in range(5))
        diffs=w[1:]^w[:-1]
        results.append(dict(nonzero_adjacent=int(np.count_nonzero(diffs)),
                            popcount_adjacent=sum(int(n).bit_count() for n in diffs),
                            widths={k:classify(w,k) for k in range(3,11)}))
    fields=list(results[0]["widths"][3])
    sums={k:{field:sum(lane["widths"][k][field] for lane in results)
             for field in fields if field!="full_bank_scratch"} for k in range(3,11)}
    for k in sums:
        sums[k]["full_bank_scratch_per_lane"]=results[0]["widths"][k]["full_bank_scratch"]
    print(json.dumps(dict(width_totals=sums, per_lane=results,
                          lane_specific_optimistic=sum(min(x["tree_optimistic"] for x in lane["widths"].values()) for lane in results),
                          adjacent_total_nonzero=sum(x["nonzero_adjacent"] for x in results),
                          adjacent_total_hamming=sum(x["popcount_adjacent"] for x in results)),indent=2))
if __name__=="__main__":
    main()

