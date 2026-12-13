"""Refit strongest imperfect donor exchanges at progressively lower counts."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
import math

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pilot import center,margin
from refit import checks,refit
from relax import relax

def trim(p,n,rng):
    while len(p)>n:
        i,j=cKDTree(p[:,:2]).query_pairs(math.sqrt(2),output_type="ndarray").T
        mv=np.maximum(0,-margin(p[i],p[j]))
        load=np.bincount(np.r_[i,j],weights=np.r_[mv*mv,mv*mv],minlength=len(p))
        choice=int(np.argmax(load*rng.uniform(.8,1.2,len(p))))
        p=np.delete(p,choice,axis=0)
    return p

def run(job):
    path,n,mode,out=job
    p=np.load(path)
    q=trim(p,n,np.random.default_rng(mode))
    target=15.99975
    if mode==1:
        target=15.992
    t,o,w=relax(center(q,target),target,1400,.30,.23)
    l=refit(center(t,16.0),16.-1e-8,.15)
    result={"start":path.name,"n":n,"mode":mode,"side_target":target,"overlap":o,"wall":w,
            "lp_side":None if l is None else l[0]}
    if l is not None:
        trial_checks=checks(l[1])
        result["v20"]=trial_checks
        if all(r["side"] is not None and float(r["side"])<16 for r in trial_checks.values()):
            name=f"offer_{path.stem}_{n}_{mode}.csv"
            with (out/name).open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,q in enumerate(l[1]):
                    writer.writerow([n*(n-1)//2+i,n,i,*[format(x,".16g") for x in q]])
            result["offer"]=name
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("starts",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    files=sorted(args.starts.glob("*.npy"))
    jobs=[(f,n,mode,args.output) for f in files for n in (242,246,250) for mode in (0,1)
          if len(np.load(f,mmap_mode="r"))>=n]
    with ProcessPoolExecutor(4) as pool, (args.output/"trials.jsonl").open("w") as stream:
        for record in pool.map(run,jobs):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
