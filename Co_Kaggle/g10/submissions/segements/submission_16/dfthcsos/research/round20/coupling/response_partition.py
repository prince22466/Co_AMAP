"""Globally repartition exact fixed-FeMoCo orbitals using couplings in a ridge dual basis."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, svd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from quantized_pursuit import read_target,fit_block
from unlock_sixth import bill,official,sha
from group_witness import witness

def balanced_partition(k,r,b,initial,prior,seed):
    # Normalize graph and embed all rows jointly. Then repeatedly solve
    # a capacity-exact assignment, moving entire blocks simultaneously.
    d=np.sqrt(np.maximum(k.sum(axis=1),1e-20))
    normalized=k/d[:,None]/d[None,:]
    _,v=eigh(normalized,subset_by_index=[len(k)-r,len(k)-1])
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-20)
    rng=np.random.default_rng(seed)
    if prior:
        centers=v[initial].mean(axis=1)
    else:
        seeds=[int(rng.integers(len(v)))]
        dist=np.full(len(v),np.inf)
        for _ in range(1,r):
            dist=np.minimum(dist,np.square(v-v[seeds[-1]]).sum(axis=1))
            seeds.append(int(np.argmax(dist)))
        centers=v[seeds]
    groups=np.arange(len(v))//b
    for _ in range(24):
        cost=cdist(v,centers,'sqeuclidean')
        if prior:cost+=prior*(groups[:,None]!=np.arange(r))
        _,slots=linear_sum_assignment(np.repeat(cost,b,axis=1))
        p=np.argsort(slots).reshape(r,b)
        nxt=v[p].mean(axis=1)
        if np.max(np.abs(nxt-centers))<1e-12:break
        centers=nxt
    overlap=np.array([np.bincount(groups[i],minlength=r) for i in p])
    old,new=linear_sum_assignment(-overlap.T)
    assert np.array_equal(old,np.arange(r))
    return np.sort(p[new],axis=1)

def match_addresses(groups):
    # Retain exact unchanged source addresses whenever possible, then
    # assign the remaining words in increasing original address order.
    out=np.empty_like(groups)
    r,b=groups.shape
    for i,ids in enumerate(groups):
        slots=np.arange(i*b,(i+1)*b)
        fixed=np.isin(slots,ids)
        out[i,fixed]=slots[fixed]
        out[i,~fixed]=np.sort(ids[~np.isin(ids,slots)])
    return out

def accum_fit(h,coords,w,c,sweeps,order):
    z=list(w.transpose(0,2,1)@coords)
    residual=h.copy()
    for x in z:residual-=x.T@x
    trace=[float(np.linalg.norm(residual))]
    for _ in range(sweeps):
        for g in order:
            residual+=z[g].T@z[g]
            _,w[g],z[g]=fit_block(residual,coords[g],c)
            residual-=z[g].T@z[g]
        trace.append(float(np.linalg.norm(residual)))
        assert trace[-1]<=trace[-2]+1e-9
    return w, trace

def run(a):
    t,pair,edges=read_target(a.source)
    with np.load(a.exact) as src:d=dict(src)
    u=d['u'];w=d['w'];r,b,c=w.shape
    f=pair.feature(u.reshape(-1,pair.n))
    left,s,v=svd(f,full_matrices=False)
    # QR/SVD residual is a lower bound for frozen multisets independent of rank allocation.
    keep=s>s[0]*2e-10
    q=v[keep].T
    F=f@q;h=q.T@t@q
    h=(h+h.T)*.5
    e2outside=max(0.,np.vdot(t,t).real-np.vdot(h,h).real)
    oldz=w.transpose(0,2,1)@F.reshape(r,b,-1)
    res=h.copy()
    for x in oldz:res-=x.T@x
    np.testing.assert_array_equal(edges,d['tree_edges'])
    assert int(d['bits'])==6
    frozen=np.arange(r*b).reshape(r,b)
    # Encode the target in ridge-dual atom coordinates. Not a signed circuit:
    # these coefficients are a clustering heuristic; PSD is refit afterwards.
    ridge=a.ridge*s[0]**2
    dual=(left[:,keep]*(s[keep]/(s[keep]**2+ridge)))
    ktarget=np.square((dual@h)@dual.T)
    kresidual=np.square((dual@res)@dual.T)
    def normalize(x):
        np.fill_diagonal(x,0.)
        return x/max(x.sum(),1.e-100)
    ktarget=normalize(ktarget);kresidual=normalize(kresidual)
    k=(1-a.residual_mix)*ktarget+a.residual_mix*kresidual
    arms={'frozen':frozen}
    for i,prior in enumerate(a.priors):
        arms[f'joint-{i}']=match_addresses(balanced_partition(k,r,b,frozen,prior,a.seed))
    a.out.mkdir(parents=True,exist_ok=True)
    words=d['actual'][pair.n:]
    plan=[]
    summary=dict(shape=[r,b,c],gate_ha=.020,source_sha256=sha(a.source),input_sha256=sha(a.exact),
                 ridge_factor=a.ridge,residual_mix=a.residual_mix,seed=a.seed,priors=a.priors,
                 span_dimension=int(keep.sum()),rank_truncated_all_repartitions_span_estimate_Ha=float(np.sqrt(e2outside)),arms=plan)
    def save(): (a.out/'receipt.json').write_text(json.dumps(summary,indent=2)+'\n')
    save()
    # Use common zero initialization and equally many cyclic block updates
    # to isolate grouping effect rather than old coefficient warm-start.
    for name,p in arms.items():
        np.testing.assert_array_equal(np.sort(p.ravel()),frozen.ravel())
        orbit=u.reshape(-1,pair.n)[p]
        actual=np.concatenate([d['actual'][:pair.n],words[p.ravel()]])
        _,inds=np.unique(p.ravel(),return_index=True)
        assert len(inds)==r*b
        worth=float(sum(k[np.ix_(ids,ids)].sum() for ids in p))
        wc,trace=accum_fit(h,F[p],np.zeros_like(w),c,a.sweeps,range(r))
        E2,decoded=official(actual,wc,pair,edges,b)
        np.testing.assert_allclose(orbit,decoded,atol=5e-14,rtol=0.)
        np.testing.assert_allclose(E2,np.hypot(trace[-1],np.sqrt(e2outside)),atol=2e-9)
        cards=bill(actual,wc.shape)
        num_move=int(np.count_nonzero(p//b!=frozen//b))
        witness_8=witness(t,f[p],a.witness_sweeps)
        nz=f[p].reshape(r,b,-1)
        floor=witness_8['combined_floor_Ha']
        assert floor<E2+1.e-8
        gpath=a.out/f'{name}.npz'
        np.savez_compressed(gpath,actual=actual,u=decoded,w=wc,tree_edges=edges,bits=6,words=words[p])
        row=dict(arm=name,moved_group_rows=num_move,
            groups_changed=int(np.count_nonzero(np.any(p//b!=frozen//b,axis=1))),
            exact_word_E2_Ha=E2,matched_trace_Ha=np.hypot(trace,np.sqrt(e2outside)).tolist(),
            graph_weight_kept=worth,group_PSD_floor_Ha=floor,group_floor_sweep=witness_8['best']['sweep'],
            exact_encoded_lookup_bills=cards,output_sha256=sha(gpath))
        plan.append(row);save()
        print(json.dumps({k:v for k,v in row.items() if k != 'exact_encoded_lookup_bills'}),flush=True)

def test():
    # Ungrouped known pairs are replaced by two correct two-atom groups.
    k=np.full((4,4),.001);np.fill_diagonal(k,0.)
    for (i,j) in ((0,2),(1,3)):k[i,j]=k[j,i]=1.
    p=match_addresses(balanced_partition(k,2,2,np.arange(4).reshape(2,2),0,123))
    assert {frozenset(x) for x in p}=={frozenset([0,2]),frozenset([1,3])},p
    print('PASS: recovers both true strongly coupled pairs and preserves slots')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path);p.add_argument('--exact',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--sweeps',type=int,default=5);p.add_argument('--witness-sweeps',type=int,default=8)
    p.add_argument('--seed',type=int,default=38393);p.add_argument('--ridge',type=float,default=.0025)
    p.add_argument('--priors',nargs='+',type=float,default=[0,.18,.38])
    p.add_argument('--residual-mix',type=float,default=.65);p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:test()
    else:run(a)
