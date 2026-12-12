"""Small symmetric generator: distort the Göbel formula, not S13 coordinates."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from gates import gobel
from pilot import center,half,margin
from refit import checks,refit
from relax import relax

def orbit(q,k):
    blocks=[]
    for a in range(k):
        t=a*2*np.pi/k
        c,s=np.cos(t),np.sin(t)
        rot=np.rint(np.array([[c,s],[-s,c]]))
        blocks.append(np.c_[q[:,:2]@rot,q[:,2]])
    return np.vstack(blocks)

def generators(k):
    q=gobel()
    if k==4:
        return q[(q[:,0]>1e-8)&(q[:,1]>=-1e-8)]
    return q[(q[:,0]>1e-8)|((abs(q[:,0])<=1e-8)&(q[:,1]>0))]

def optimize(p,L,k,budget=.18):
    count=len(p)*k
    i,j=np.triu_indices(count,1)
    epsilon=2e-6
    def loss(a):
        q=orbit(a.reshape(-1,3),k)
        delta=np.maximum(3e-8-margin(q[i],q[j]),0.)
        h=half(q[:,2,None])
        wall=np.maximum(h+abs(q[:,:2])-L/2,0.)
        return float(delta@delta+np.sum(wall*wall))
    d=np.tile([budget,budget,budget*.8],len(p))
    r=minimize(loss,p.ravel(),method="L-BFGS-B",bounds=list(zip(p.ravel()-d,p.ravel()+d)),
               options={"eps":epsilon,"maxiter":500,"ftol":1e-15,"gtol":1e-10,"maxfun":18000})
    return orbit(r.x.reshape(-1,3),k),float(r.fun)

def trial(job):
    steps,amp,key,L,out=job
    base=generators(steps)
    assert len(base)*steps==28
    rng=np.random.default_rng(key+804)
    p=base+rng.normal(0.,amp,base.shape)
    q,err=optimize(p,L,steps)
    repaired,o,w=relax(center(q,L),L,1000,.19,.18)
    modes=[("orbit",q),("released",repaired)]
    row={"symmetry":steps,"amp":amp,"key":key,"side_target":L,"orbit_loss":err,
         "full_violation":max(o,w),"checks":[]}
    for mode,c in modes:
        fit=refit(center(c,5.829),5.829,.14)
        if fit is None:
            continue
        L1,p1=fit
        v=checks(p1)
        if not all(r["side"] is not None for r in v.values()):
            continue
        score=max(float(r["side"]) for r in v.values())
        row["checks"].append(dict(mode=mode,score=score,parser=v))
        if score<5.824444616674064-2e-7:
            dst=out/f"offer_{steps}_{amp}_{key}_{L}_{mode}.csv"
            with dst.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,p in enumerate(p1):
                    writer.writerow([28*27//2+i,28,i,*[format(u,".16g") for u in p]])
            row["offer"]=dst.name
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    specs=list(product((2,4),(0.,.024,.075),range(3),(5.82484,5.826)))
    with ProcessPoolExecutor(5) as pool, (args.output/"trials.jsonl").open("w") as stream:
        for record in pool.map(trial,[(*s,args.output) for s in specs]):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
