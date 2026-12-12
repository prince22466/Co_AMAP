"""Cook independent bearings then fuse their conflict graphs exactly."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from pilot import margin
from refit import checks
from sliding import sliding_lattice

def edges(p,q,clearance):
    pairs=cKDTree(p[:,:2]).sparse_distance_matrix(cKDTree(q[:,:2]),np.sqrt(2)+1e-7,
                                                   output_type='coo_matrix')
    i,j=pairs.row,pairs.col
    hit=margin(p[i],q[j])<clearance
    return csr_matrix((np.ones(int(hit.sum()),dtype=np.int8),(i[hit],j[hit])),shape=(len(p),len(q)))

def optimum(g,witness=False,swap=False):
    if swap:
        g=g.T.tocsr()
    matched=maximum_bipartite_matching(g,perm_type='column')
    N=g.shape[0]+g.shape[1]-int((matched>=0).sum())
    if not witness:
        return N
    # Alternating paths from unmatched left sites produce a minimum
    # vertex cover. Its complement gives the selected placements.
    reverse=np.full(g.shape[1],-1,dtype=int)
    reverse[matched[matched>=0]]=np.flatnonzero(matched>=0)
    left=matched<0
    right=np.zeros(g.shape[1],dtype=bool)
    pending=list(np.flatnonzero(left))
    while pending:
        i=pending.pop()
        for j in g.indices[g.indptr[i]:g.indptr[i+1]]:
            if right[j] or matched[i]==j:
                continue
            right[j]=True
            k=reverse[j]
            if k>=0 and not left[k]:
                left[k]=True
                pending.append(k)
    assert int(left.sum()+len(right)-right.sum())==N
    return (N,~right,left) if swap else (N,left,~right)

def variant(L,spec):
    t,phase,edge,mirror=spec
    p=sliding_lattice(L,t,phase,edge)
    if mirror:
        p[:,0]=L-p[:,0]
        p[:,2]*=-1
    return p

def control():
    # The left and right families overlap at a single site; select three.
    p=np.array([[.5,.5,0.],[1.5001,.5,0.]])
    q=np.array([[1.5001,.5,0.],[2.5002,.5,0.]])
    g=edges(p,q,2e-8)
    z,i,j=optimum(g,True)
    assert z==3
    v=checks(np.r_[p[i],q[j]])
    assert all(x['reason']=='ok' for x in v.values())
    # Compare against full cardinality enumeration on small arbitrary
    # incidence matrices, including isolated and completely blocked sites.
    rng=np.random.default_rng(108)
    for k in range(50):
        a=rng.random((4,5))<rng.random()
        best=max(sum(x)+sum(y) for x in product((False,True),repeat=4)
                 for y in product((False,True),repeat=5) if not a[np.ix_(x,y)].any())
        for swap in (False,True):
            n,i,j=optimum(csr_matrix(a),True,swap)
            assert n==best and not a[np.ix_(i,j)].any()
    return v

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    v=control()
    results=[]
    for L,ref in ((15.96288,236),(15.9828358,236),(17.9844,302)):
        base=[*product(np.linspace(.012,.43,25),(0.,.25,.5,.75),(0.,.5,1.))]
        ranked=sorted([(len(variant(L,(*s,False))),s) for s in base],reverse=True)
        # Keep high-count and evenly spread candidates, not just near clones.
        a=list(dict.fromkeys([s for _,s in ranked[:18]]+base[::11]))
        b=[(*s,True) for s in a]+[(0.,f,e,False) for f,e in product((0.,.5),repeat=2)]
        bankA=[variant(L,(*s,False)) for s in a]
        bankB=[variant(L,s) for s in b]
        best=(-1,None)
        mixes=0
        gain=0
        for i,p0 in enumerate(bankA):
            for j,p1 in enumerate(bankB):
                g=edges(p0,p1,2e-8)
                n=optimum(g)
                d=n-max(len(p0),len(p1))
                if d>0:
                    mixes+=1
                gain=max(gain,d)
                if (n,d)>(best[0],best[1][2] if best[1] else -1):
                    best=(n,(i,j,d))
        n,(i,j,d)=best
        p0,p1=bankA[i],bankB[j]
        g=edges(p0,p1,2e-8)
        sols=[]
        for swap in (False,True):
            _,u,w=optimum(g,True,swap)
            v20=checks(np.r_[p0[u],p1[w]])
            assert all(x['side'] is not None and float(x['side'])<=L for x in v20.values())
            sols.append(dict(counts=[int(u.sum()),int(w.sum())],v20=v20))
        results.append(dict(side=L,count=n,straight_bound=ref,
                            positive_mix_pairs=mixes,max_gain_over_parents=gain,
                            tested=len(a)*len(b),sources=[a[i],b[j]],solutions=sols))
    p.write_text(json.dumps(dict(control_v20=v,small_graph_controls=50,cases=results),indent=2)+'\n')

if __name__=='__main__':
    main()
