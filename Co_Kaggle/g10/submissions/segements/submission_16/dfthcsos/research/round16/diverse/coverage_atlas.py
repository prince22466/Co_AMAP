"""Globally incentivized packed-direction coverage for the fixed FeMoCo atlas."""
import argparse, json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target
from polar_atlas import atlas_index, slot_fit, update, final

def greedy(sq,pkg,diag,seed,width,uncovered,price,edge_sq):
    n=len(sq); selected=np.zeros(n,dtype=bool); chosen=[]
    add=seed
    marg=np.zeros(n)
    d=np.diag(sq)
    while True:
        add=np.unique(add[~selected[add]])
        if len(add):
            selected[add]=True
            chosen.extend(add.tolist())
            marg+=2*sq[:,add].sum(axis=1)
        if len(chosen)==width: break
        free=~selected[pkg]
        sizes=free.sum(axis=1)
        base=edge_sq*(free[:,:,None]&free[:,None,:])
        gain=base.sum(axis=(1,2))+(marg[pkg]*free).sum(axis=1)
        bonus=.04*d[pkg[:,0]]*free[:,0]
        if price:
            bonus=bonus+price*(uncovered[pkg]*free).sum(axis=1)
        rank=(gain+bonus)/np.maximum(sizes,1)
        rank[(sizes==0)|(sizes>width-len(chosen))]=-np.inf
        pick=int(np.argmax(rank))
        if not np.isfinite(rank[pick]):
            solo=diag[~selected[diag]]
            pick=solo[np.argmax(d[solo]+marg[solo]+price*uncovered[solo])]
            add=np.array([pick])
        else: add=pkg[pick]
    return np.array(sorted(chosen),dtype=np.int64)

def optimize(target,pair,groups,width,cap,sweeps,seeds,price,pair_price=0.):
    off,diag,pkg=atlas_index(pair)
    held=[]
    res=target.copy()
    trace=[]
    visits=np.zeros(len(target),np.int64)
    pair_count=np.zeros(target.shape,np.uint8) if pair_price else None
    target_sq=np.square(target) if pair_price else None
    if pair_count is not None and groups>255:
        raise ValueError("pair-count latency fixture assumes at most 255 groups")
    for sweep in range(sweeps+1):
        for g in (range(groups) if sweep%2==0 else reversed(range(groups))):
            if sweep:
                prev,old=held[g]
                visits[prev]-=1
                if pair_price: pair_count[np.ix_(prev,prev)]-=1
                update(res,prev,old,+1)
                pv,pz=slot_fit(res,prev,cap)
                best=(pv,prev,pz)
            else: best=None
            sq=res**2; sq_diag=np.diag(sq)
            unseen=visits==0
            reward=pair_price*target_sq*(pair_count==0) if pair_price else None
            if sweep:
                best=(best[0]+price*np.count_nonzero(unseen[prev])+
                      (float(reward[np.ix_(prev,prev)].sum()) if pair_price else 0.),prev,pz)
            augmented=sq+reward if pair_price else sq
            merit=np.sqrt(sq_diag*sq.sum(axis=1))
            diag_order=diag[np.argsort(-merit[diag],kind="stable")[:seeds]]
            off_order=off[np.argsort(-merit[off],kind="stable")]
            edge_sq=augmented[pkg[:,:,None],pkg[:,None,:]]
            for j,root in enumerate(diag_order):
                seed=pkg[np.searchsorted(off,off_order[j//2])] if j%2 else np.array([root])
                sel=greedy(augmented,pkg,diag,seed,width,unseen,price,edge_sq)
                v,z=slot_fit(res,sel,cap)
                s=v+price*np.count_nonzero(unseen[sel])+(float(reward[np.ix_(sel,sel)].sum()) if pair_price else 0.)
                if best is None or s>best[0]+1e-13:
                    best=(s,sel,z)
            _,sel,z=best
            update(res,sel,z,-1)
            visits[sel]+=1
            if pair_price: pair_count[np.ix_(sel,sel)]+=1
            if sweep:held[g]=(sel,z)
            else:held.append((sel,z))
        row=dict(sweep=sweep,error_2_ha=float(np.linalg.norm(res)),
                 channels=sum(len(z) for _,z in held),
                 union_dimension=int(np.count_nonzero(visits)))
        row["coverage_objective"]=row["error_2_ha"]**2-price*row["union_dimension"]
        if pair_price:
            row["covered_target_energy_ha_squared"]=float(target_sq[pair_count>0].sum())
            row["coverage_objective"]-=pair_price*row["covered_target_energy_ha_squared"]
        trace.append(row)
        print(price,json.dumps(row),flush=True)
    return held,trace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--incumbent",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--groups",type=int,default=27)
    p.add_argument("--width",type=int,default=23);p.add_argument("--channels",type=int,default=12)
    p.add_argument("--sweeps",type=int,default=2);p.add_argument("--seeds",type=int,default=6)
    p.add_argument("--price",type=float,required=True);p.add_argument("--pair-price",type=float,default=0.)
    a=p.parse_args()
    a.arm="coverage-"+str(a.price).replace(".","p")
    if a.pair_price:a.arm+="-pair"+str(a.pair_price).replace(".","p")
    t,pair,edges=read_target(a.source)
    with np.load(a.incumbent,allow_pickle=False) as dat:
        one=dat["actual"][:pair.n]
        assert int(dat["bits"])==6
        np.testing.assert_array_equal(edges,dat["tree_edges"])
    held,trace=optimize(t,pair,a.groups,a.width,a.channels,a.sweeps,a.seeds,a.price,a.pair_price)
    final(a,t,pair,edges,held,trace,one)
    path=a.out/(a.arm+".json")
    rec=json.loads(path.read_text())
    rec.update(price_per_uncovered_direction_ha_squared=a.price, pair_price=a.pair_price, seeds=a.seeds, sweeps=a.sweeps)
    path.write_text(json.dumps(rec,indent=2)+"\n")

if __name__=="__main__":main()
