"""Equal-size extra row pools from the missing FeMoCo cross block."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr
from union_rank import solve
from quantized_pursuit import quantize, read_target
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path); p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--bills",action="store_true")
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.archive,allow_pickle=False) as d:
        u=reconstruct_u_vectors(d["actual"][pair.n:]/(1<<(int(d["bits"])-1)),edges)
    f=np.unique(pair.feature(u),axis=0)
    q=qr(f.T,mode="economic",pivoting=True,check_finite=False)[0]
    z=t@q
    z-=q@(q.T@z)
    vals,v=eigh(z.T@z,subset_by_index=(q.shape[1]-48,q.shape[1]-1),check_finite=False)
    assert np.min(vals)>0.
    modes=(z@v/np.sqrt(vals)).T[::-1]
    ev=np.linalg.eigh(pair.unpack(modes))[1]
    guided=np.concatenate((ev[:,:,0],ev[:,:,-1]),axis=0)
    rng=np.random.default_rng(814035)
    rnd=rng.normal(size=guided.shape); rnd/=np.linalg.norm(rnd,axis=1,keepdims=True)
    results={}
    if a.bills:
        from unlock_sixth import bill
        with np.load(a.archive,allow_pickle=False) as d:
            base, shape = d["actual"], d["w"].shape
        _, first = np.unique(pair.feature(u),axis=0,return_index=True)
        duplicates = np.setdiff1d(np.arange(len(u)),first)
        positions_rng = np.random.default_rng(4260)
        positions_rng.shuffle(duplicates)
        bills = {}
        for n in (24,96):
            for name,pool in (("guided", guided),("random", rnd)):
                # For a partial arm use equal counts from +/- ends of each mode.
                chosen=np.r_[np.arange(n//2),48+np.arange(n//2)]
                pos=duplicates[:n]
                words,_=quantize(pool[chosen],edges,6)
                trial=base.copy()
                trial[pair.n+pos]=words
                bills[f"{name}_{n}"]=dict(replaced_slots=pos.tolist(), count=n,
                                         resources=bill(trial,shape))
                print(f"{name}_{n}",bills[f"{name}_{n}"],flush=True)
    else:
        bills = None
    for name,pool in [("none",guided[:0]),("guided_b6",quantize(guided,edges,6)[1]),
                      ("random_b6",quantize(rnd,edges,6)[1]),
                      ("guided_continuous",guided),("random_continuous",rnd)]:
        frame=np.concatenate([f,pair.feature(pool)],axis=0)
        results[name]=dict(rows_appended=len(pool),**solve(t,frame,[300]))
        print(name,results[name],flush=True)
    out={"source_sha256":sha256(a.s14.read_bytes()).hexdigest(),
         "input_sha256":sha256(a.archive.read_bytes()).hexdigest(),
         "seed":814035,"source_unique_rows":len(f),"results":results,"replacement_resources":bills}
    a.output.write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
