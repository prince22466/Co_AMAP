"""Fresh compact FeMoCo atlas using exact two-orbital polarization charts."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from quantized_pursuit import read_target, quantize
from unlock_sixth import bill, official, sha

def atlas_index(pair):
    off=np.flatnonzero(pair.i!=pair.j)
    diag=np.flatnonzero(pair.i==pair.j)
    pkg=np.column_stack((off,diag[pair.i[off]],diag[pair.j[off]]))
    return off,diag,pkg

def greedy_coords(sq, pkg, pids, seed, width, coverage):
    """Grow one support using block marginal per newly required coordinate."""
    n=len(sq); selected=np.zeros(n,dtype=bool); chosen=[]
    add=seed
    marg=np.zeros(n)
    edges_sq=sq[pkg[:,:,None],pkg[:,None,:]]
    while True:
        add=np.unique(add[~selected[add]])
        if len(add):
            selected[add]=True
            chosen.extend(add.tolist())
            marg+=2*sq[:,add].sum(axis=1)
        if len(chosen)==width: break
        available=~selected[pkg]
        sizes=available.sum(axis=1)
        base=edges_sq*(available[:,:,None]&available[:,None,:])
        gain=base.sum(axis=(1,2))+(marg[pkg]*available).sum(axis=1)
        rank=(gain + coverage * np.diag(sq)[pkg[:,0]]*available[:,0])/np.maximum(sizes,1)
        rank[(sizes==0) | (sizes>width-len(chosen))]=-np.inf
        pick=int(np.argmax(rank))
        if not np.isfinite(rank[pick]):
            # Only add a standalone diagonal with leftover capacity.
            solo=pids[~selected[pids]]
            pick=solo[np.argmax(np.diag(sq)[solo]+marg[solo])]
            add=np.array([pick])
        else: add=pkg[pick]
    return np.array(sorted(chosen),dtype=np.int64)

def slot_fit(res,sel,cap):
    val,vec=eigh(res[np.ix_(sel,sel)],check_finite=False)
    keep=np.flatnonzero(val>1e-13)[-cap:]
    z=(vec[:,keep]*np.sqrt(val[keep])).T
    return float(np.sum(val[keep]**2)),z

def update(res,sel,z,scale):
    res[np.ix_(sel,sel)]+=scale*(z.T@z)

def optimize(target,pair,groups,width,cap,sweeps,arm,width_seeds):
    off,diag,pkg=atlas_index(pair)
    if width%2!=1: raise ValueError("use odd width for matched stars")
    held=[]
    res=target.copy()
    trace=[]
    for sweep in range(sweeps+1):
        for g in (range(groups) if sweep%2==0 else reversed(range(groups))):
            if sweep:
                prev,old=held[g]
                update(res,prev,old,+1)
                pv,pz=slot_fit(res,prev,cap)
                best=(pv,prev,pz)
            else: best=None
            sq=res**2; sq_diag=np.diag(sq)
            # Use capacity-aware shortlist of anchor diagonals (star)
            # or both diagonal and pair-coordinate anchors (forest).
            density=sq.sum(axis=1)
            merit=np.sqrt(sq_diag*density)
            seeds=diag[np.argsort(-merit[diag],kind="stable")[:width_seeds]]
            for j,root in enumerate(seeds):
                if arm=="star":
                    orb=pair.i[root]
                    avail=pkg[(pair.i[off]==orb)|(pair.j[off]==orb)]
                    seed=np.array([root])
                else:
                    avail=pkg
                    alt=np.argsort(-merit[off],kind="stable")
                    seed=pkg[alt[j//2]] if j%2 else np.array([root])
                sel=greedy_coords(sq,avail,diag,seed,width,coverage=.04)
                v,z=slot_fit(res,sel,cap)
                if best is None or v>best[0]+1e-13:
                    best=(v,sel,z)
            _,sel,z=best
            update(res,sel,z,-1)
            if sweep:held[g]=(sel,z)
            else:held.append((sel,z))
        row=dict(sweep=sweep,error_2_ha=float(np.linalg.norm(res)),
                 channels=sum(len(z) for _,z in held),
                 union_dimension=len(np.unique(np.concatenate([sel for sel,_ in held]))))
        trace.append(row)
        print(arm,json.dumps(row),flush=True)
    return held,trace

def make_orbitals(pair,sel):
    u=np.zeros((len(sel),pair.n))
    a,b=pair.i[sel],pair.j[sel]
    u[np.arange(len(sel)),a]=1
    m=a!=b
    u[np.flatnonzero(m),a[m]]=2**-.5
    u[np.flatnonzero(m),b[m]]=2**-.5
    return u

def chart(pair,sel,z,edges,bits,order):
    uu=make_orbitals(pair,sel)
    words,rec=quantize(uu,edges,bits)
    keys=(tuple(words.T[::-1]) if order=="lex" else tuple(-words.T[::-1]))
    idx=np.lexsort(keys) if order!="given" else np.arange(len(uu))
    words,rec=words[idx],rec[idx]
    f=pair.feature(rec)
    factor=np.linalg.solve(f[:,sel].T,z.T)
    expected=np.zeros((len(z),f.shape[1]))
    expected[:,sel]=z
    np.testing.assert_allclose(factor.T@f,expected,rtol=0.,atol=5e-14)
    return words,rec,factor

def final(args,t,pair,edges,held,trace,one):
    d=args.out;d.mkdir(parents=True,exist_ok=True)
    r,b,c=args.groups,args.width,args.channels
    e2=trace[-1]["error_2_ha"]
    words,u,w=[],[],[]; records=[]; arrays={}
    for order in ["given","lex","rlex"]:
        words,u,w=[],[],[]
        for sel,z in held:
            words1,u1,w1=chart(pair,sel,z,edges,6,order)
            words.append(words1);u.append(u1)
            w.append(np.pad(w1,((0,0),(0,c-len(z)))))
        words,u,w=map(np.stack,(words,u,w))
        actual=np.concatenate((one,words.reshape(r*b,-1)))
        lb=bill(actual,(r,b,c))
        arrays[order]=(actual,words,u,w)
        records.extend(dict(row_order=order,**l) for l in lb)
    win=min(records,key=lambda q:q["proxy_lambda52"])
    actual,words,u,w=arrays[win["row_order"]]
    e2o,uu=official(actual,w,pair,edges,b)
    np.testing.assert_allclose(e2,e2o,rtol=0,atol=2e-8)
    np.testing.assert_allclose(u,uu,rtol=0,atol=3e-14)
    dst=d/(args.arm+".npz")
    np.savez_compressed(dst,bits=6,actual=actual,words=words,tree_edges=edges,w=w,u=u)
    union=np.unique(np.concatenate([sel for sel,_ in held]))
    q2=float(np.sum(t*t)-np.sum(t[np.ix_(union,union)]**2))
    rec=dict(scope="fixed FeMoCo E2-only molecular test, not score",arm=args.arm,
             source_sha256=sha(args.source),fixed_one_body_from_sha256=sha(args.incumbent),
             archive_sha256=sha(dst),shape=[r,b,c],trace=trace,actual_e2_ha=e2o,
             unrestricted_signed_union_floor_ha=float(np.sqrt(max(0.,q2))),
             distinct_union_diagonal=int(np.sum(pair.i[union]==pair.j[union])),
             distinct_union_off_diagonal=int(np.sum(pair.i[union]!=pair.j[union])),
             atlas_at_lambda52=records,best_resource_scenario=win)
    (d/(args.arm+".json")).write_text(json.dumps(rec,indent=2)+"\n")
    print(args.arm,"done",json.dumps(rec),flush=True)

def test():
    from quantized_pursuit import PairBasis
    # In a five-orbital pair space, exact polarization works on
    # branching angle order as long as every orbit row is constructed from
    # only one coordinate, or an equal sum of two coordinates.
    pair=PairBasis(5)
    _,_,pkg=atlas_index(pair)
    ids=np.unique(pkg[[0,2,4,8]])
    z=np.random.default_rng(42).standard_normal((3,len(ids)))
    edges=np.array([[0,1],[0,2],[1,3],[2,4]])
    for order in ["given","lex","rlex"]:chart(pair,ids,z,edges,6,order)
    print("PASS: packed-coordinate polarization and six-bit branching chart")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path);p.add_argument("--incumbent",type=Path)
    p.add_argument("--out",type=Path);p.add_argument("--groups",type=int,default=27)
    p.add_argument("--width",type=int,default=23);p.add_argument("--channels",type=int,default=12)
    p.add_argument("--sweeps",type=int,default=2);p.add_argument("--seeds",type=int,default=6)
    p.add_argument("--arm",choices=["star","forest"],default="forest")
    p.add_argument("--selftest",action="store_true");a=p.parse_args()
    if a.selftest: test();return
    t,pair,edges=read_target(a.source)
    with np.load(a.incumbent,allow_pickle=False) as dat:
        one=dat["actual"][:pair.n]
        assert int(dat["bits"])==6
        np.testing.assert_array_equal(edges,dat["tree_edges"])
    held,trace=optimize(t,pair,a.groups,a.width,a.channels,a.sweeps,a.arm,a.seeds)
    final(a,t,pair,edges,held,trace,one)

if __name__=="__main__":main()
