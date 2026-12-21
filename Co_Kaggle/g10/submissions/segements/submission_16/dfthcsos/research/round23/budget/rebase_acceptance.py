"""Price-accurate fixed-FeMoCo cohort admission with matched stock control.

Exact means the deterministic capped order-3 output basis on J8/low6, not
an optimum over all circuits. Final independent J8 emissions are performed
with the prior round's emitter; this script never edits verifier code.
"""
import argparse
from functools import lru_cache
from itertools import permutations, product
import json
from pathlib import Path
import time
import numpy as np
from bounded_mixed import bounded, batch_deltas, bit_table
from compact_lookup_frontier import dfs_dims, score_card
from diverse_cohort import options, pad, seeds_by_group
from dead_branch_completion import dead_mask
from quantized_pursuit import fit_block, read_target
from unlock_sixth import charge, official, orbit, sha

J=8
BITS=6
LOW=6

@lru_cache(maxsize=4096)
def batch_bill(blob,n):
    d=np.frombuffer(blob,dtype=np.int64).reshape(n,J)
    _,_,q=bounded(bit_table(d,BITS),LOW,3)
    tr=q["trace"]
    _,fixed=dfs_dims((n-1).bit_length(),BITS*J,LOW,0)
    return fixed + (tr[-1]["mixed_toffoli"] if tr else 0)

def tc(a, rebased):
    n=len(a)
    out=[]
    for d in batch_deltas(a,J):
        blob=np.ascontiguousarray(d,dtype=np.int64).tobytes()
        out.append(batch_bill(blob,n) if rebased else charge(blob,n,J)[0])
    return int(sum(out))

def slots_options(a, start, slots, ws, ix, edges):
    """Enumerate both placements and both sextant word representations per row."""
    out=set()
    original=a[start+slots]
    for order in permutations(ix):
        for signs in product(range(2),repeat=2):
            words=np.stack([ws[i,s] for i,s in zip(order,signs,strict=True)])
            dead=dead_mask(words,edges,BITS)
            words=np.where(dead,original,words)
            key=words.tobytes()
            if key not in out:
                out.add(key)
                b=a.copy()
                b[start+slots]=words
                yield order, signs, b

def block_quality(tminus,z):
    return float(2*np.sum((z@tminus)*z)-np.square(z@z.T).sum())

def screen(name, seed, ws, f, t, pair, edges, pools, order, args,
           init_stock, init_rebase, basecard):
    clock=time.monotonic()
    cap=basecard["cap_at_lambda52"]
    offset=init_stock-init_rebase
    r,b,c=ws.shape
    n=pair.n
    a=seed.copy()
    w=ws.copy()
    features=f.copy()
    x=w.transpose(0,2,1)@features
    flat=x.reshape(r*c,-1)
    res=t-flat.T@flat
    history=[]
    method=name=="rebased"
    for g in order:
        start=n+g*b
        tminus=res+x[g].T@x[g]
        _,best_w,best_z=fit_block(tminus,features[g],c)
        best_z=pad(best_z,c)
        row=dict(group=int(g),accepted=False,exact_reprices=0,raw_layouts=0)
        if name!="frozen":
            other=np.delete(x,g,axis=0).reshape((r-1)*c,-1)
            slots,_,opts=options(tminus,other,features[g],x[g],pools[g],c,
                                 args.pairs,0.,None)
            base_raw=tc(a,False)
            base_cost=tc(a,True) if method else base_raw-offset
            viable=[]
            for _,dg,_,_,i,j in opts:
                stock=[]
                for idx, signs, cand in slots_options(a,start,slots,pools[g][0],(i,j),edges):
                    raw=tc(cand,False)
                    stock.append((raw,idx,signs,cand))
                stock.sort(key=lambda t:t[:3])
                row["raw_layouts"]+=len(stock)
                for raw,idx,signs,cand in stock[:args.layouts]:
                    if method: row["exact_reprices"]+=1
                    bill=tc(cand,True) if method else raw-offset
                    if bill<=cap:
                        viable.append((dg-args.cost_weight*max(0.,bill-base_cost),
                                       dg,-bill,-raw,idx,signs,cand))
            row["geometry_pairs"]=len(opts)
            row["admissible_layouts"]=len(viable)
            if viable:
                _,dg,bill,raw,idx,sg,cand=max(viable,key=lambda z:z[:4])
                bill=-bill;raw=-raw
                fg=features[g].copy()
                fg[slots]=pools[g][1][list(idx)]
                actual_fg=pair.feature(orbit(cand[start+slots],edges))
                np.testing.assert_allclose(fg[slots],actual_fg,atol=4.e-14)
                _,nw,nz=fit_block(tminus,fg,c)
                nz=pad(nz,c)
                gain=block_quality(tminus,nz)-block_quality(tminus,best_z)
                np.testing.assert_allclose(gain,dg,rtol=3.e-5,atol=5.e-9)
                assert gain>2.e-10
                best_w,best_z=nw,nz
                a=cand
                features[g]=fg
                row.update(accepted=True,source_slots=slots.tolist(), pool_indices=list(idx),
                           sign_choices=list(sg),exact_E2_sq_gain=gain,
                           raw_T_per_pass=raw, admission_T_per_pass=bill,
                           admission_T_delta=bill-base_cost)
        w[g],x[g]=best_w,best_z
        res=tminus-best_z.T@best_z
        row["visit_E2_Ha"]=float(np.linalg.norm(res))
        history.append(row)
        print(name,json.dumps(row),flush=True)
    e,u=official(a,w,pair,edges,b)
    np.testing.assert_allclose(e,np.linalg.norm(res),atol=8.e-9,rtol=0.)
    np.testing.assert_array_equal(a[:n],seed[:n])
    new_features=pair.feature(u)
    final_rank=int(np.linalg.matrix_rank((w.transpose(0,2,1)@new_features).reshape(r*c,-1),tol=1.e-8))
    raw=tc(a,False)
    rebased=tc(a,True)
    card=score_card(w.shape,BITS,J,rebased,basecard["angle_width"],"bounded mixed basis")
    archive=args.out/(name+".npz")
    np.savez_compressed(archive,actual=a,u=u,w=w,bits=BITS,tree_edges=edges,
                        words=a[n:].reshape(r,b,-1))
    seed_u=orbit(seed[n:],edges).reshape(r,b,n)
    changed=np.abs(np.sum(seed_u*u,axis=2))<1-3.e-14
    return dict(E2_Ha=e,rank=final_rank,changed_rows=int(changed.sum()),
                changed_groups=int(np.any(changed,axis=1).sum()),
                exact_stock_T_pass=raw,exact_rebased_T_pass=rebased,card=card,
                final_J8_proxy_cap_ok=rebased<=cap,sha256=sha(archive),
                seconds=time.monotonic()-clock,trace=history)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("s14","seed","out"):p.add_argument(x,type=Path)
    p.add_argument("--pairs",type=int,default=10)
    p.add_argument("--layouts",type=int,default=2)
    p.add_argument("--width",type=int,default=4)
    p.add_argument("--cost-weight",type=float,default=.0004)
    p.add_argument("--arms",nargs="+",default=("frozen","surrogate","rebased"),
                   choices=("frozen","surrogate","rebased"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(args.s14)
    with np.load(args.seed,allow_pickle=False) as d:
        seed=d["actual"]
        ws=d["w"]
        assert int(d["bits"])==BITS
        np.testing.assert_array_equal(edges,d["tree_edges"])
    r,b,c=ws.shape
    f=pair.feature(orbit(seed[pair.n:],edges)).reshape(r,b,-1)
    pools=seeds_by_group(t,f,ws,pair,edges,args.width)
    # Fixed high-opportunity ordering, computed once from identical seed.
    order=np.argsort([-sum(x[2]) for x in pools],kind="stable")
    raw=tc(seed,False)
    rebased=tc(seed,True)
    q,_=dfs_dims((len(seed)-1).bit_length(),BITS*J,LOW,0)
    basecard=score_card(ws.shape,BITS,J,rebased,q,"bounded mixed basis")
    res=dict(source_sha256=sha(args.s14),seed_sha256=sha(args.seed),
             shape=ws.shape,stock_baseline_T_pass=raw,rebased_baseline=basecard,
             stock_surrogate_discount_T_pass=raw-rebased,group_order=order.tolist(),
             width=args.width,chemistry_pairs_per_group=args.pairs,
             layouts_repriced_per_pair=args.layouts,cost_weight=args.cost_weight,
             arms={})
    for nm in args.arms:
        row=screen(nm,seed,ws,f,t,pair,edges,pools,order,args,raw,rebased,basecard)
        print("FINAL",nm,{k:v for k,v in row.items() if k!="trace"},flush=True)
        res["arms"][nm]=row
        (args.out/"receipt.json").write_text(json.dumps(res,indent=2)+"\n")

if __name__=="__main__":
    main()
