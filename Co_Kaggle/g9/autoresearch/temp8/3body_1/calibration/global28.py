"""Generate n=28 poses from scratch and compress; no archived poses."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from pilot import center
from refit import checks,refit
from relax import relax

GOAL=5.824842912843968
S13=5.824444616674064

def generate(mode,key):
    rng=np.random.default_rng(key+8612)
    if mode=="latin":
        xy=qmc.LatinHypercube(d=2,seed=key+1).random(28)*5.8
        angle=rng.uniform(-np.pi/4,np.pi/4,28)
    elif mode=="staggered":
        xy=np.array([(x+.5*(y%2), y*np.sqrt(3)/2) for x,y in product(range(5),range(6))])
        xy=xy[np.sort(rng.choice(30,28,False))]
        xy+=rng.normal(0,.14,xy.shape)
        angle=rng.uniform(-np.pi/4,np.pi/4,28)
    else:
        xy=np.array([(x,y) for x,y in product(range(5),range(6))],float)
        xy=xy[np.sort(rng.choice(30,28,False))]
        xy+=rng.normal(0,.16,xy.shape)
        angle=np.where(xy[:,0]+.4*xy[:,1]>3.5,np.pi/4,0.)+rng.normal(0,.15,28)
    return np.c_[xy,angle]

def run(job):
    mode,key,out=job
    q=generate(mode,key)
    stage=[]
    boundary=[6.5,6.18,5.99,5.89,5.845,GOAL]
    # At every stage use a larger wall before compressing only initially;
    # all sides and thresholds are preset and shared across families.
    certificates=[]
    for t in boundary:
        q,o,w=relax(center(q,t),t,1150,.54,.39)
        stage.append(dict(target=t,max_violation=max(o,w)))
        if t>=5.89:
            continue
        r=refit(center(q,6.05),6.05,.14)
        if r is None:
            continue
        returned=checks(r[1])
        sides=[c["side"] for c in returned.values()]
        if any(s is None for s in sides):
            continue
        L=max(float(s) for s in sides)
        certificates.append(dict(side=L,at=t))
        if L<S13-2e-7:
            dest=out/f"offer_{mode}_{key}_{t}.csv"
            with dest.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,p in enumerate(r[1]):
                    writer.writerow([28*27//2+i,28,i,*[format(u,".16g") for u in p]])
    return dict(mode=mode,key=key,stages=stage,certificates=certificates)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    specs=list(product(("latin","staggered","fault"),range(24)))
    with ProcessPoolExecutor(5) as pool, (args.out/"trials.jsonl").open("w") as stream:
        for record in pool.map(run,[(*s,args.out) for s in specs]):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
