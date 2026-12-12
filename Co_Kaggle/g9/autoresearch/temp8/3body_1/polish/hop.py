"""Full-count packing polishing: local rigid cluster moves versus diffuse perturbations."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from closure import load,side
from pilot import center
from refit import checks,refit
from relax import relax

def transform(p,key,mode,amplitude):
    rng=np.random.default_rng(key)
    q=p.copy()
    xy=q[:,:2]
    which=int(rng.integers(len(q)))
    pivot=xy[which].copy()
    if mode=="cluster":
        order=np.argsort(np.linalg.norm(xy-pivot,axis=1))
        number=min(len(p),5+key%18)
        chosen=order[:number]
        t=amplitude*(-1)**key
        c,s=np.cos(t),np.sin(t)
        xy[chosen]=(xy[chosen]-pivot)@np.array([[c,s],[-s,c]])+pivot
        xy[chosen]+=t*np.array([.42,-.33])
        q[chosen,2]+=t
    elif mode=="diffuse":
        q+=rng.normal(0,amplitude*.20,q.shape)
    elif mode=="reflected":
        order=np.argsort(np.linalg.norm(xy-pivot,axis=1))
        chosen=order[:(5+key%18)]
        t=(key%8)*np.pi/8+amplitude*2
        c,s=np.cos(t),np.sin(t)
        transform=np.array([[c,s],[s,-c]])
        xy[chosen]=(xy[chosen]-pivot)@transform+pivot
        q[chosen,2]=t-q[chosen,2]
    return q

def run(item):
    p,n,old,target,mode,key,amp,out=item
    q=transform(p,key,mode,amp)
    # First relax at a loose wall; then contract around the rebuilt contacts.
    q,_,_=relax(center(q,old+.008),old+.008,400,.28,.27)
    q,overlap,wall=relax(center(q,target),target,950,.24,.25)
    cert=refit(center(q,old),old-2e-8,.15)
    row={"n":n,"old":old,"target":target,"mode":mode,"key":key,"amp":amp,
         "overlap":overlap,"wall":wall,"lp_side":None if cert is None else cert[0]}
    if cert is not None:
        row["v20"]=checks(cert[1])
        if all(r["side"] is not None and float(r["side"])<old for r in row["v20"].values()):
            dst=out/f"offer_{n}_{mode}_{key}_{amp}.csv"
            with dst.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,q in enumerate(cert[1]):
                    writer.writerow([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in q]])
            row["offer"]=dst.name
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("frontier",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    p=load(args.baseline)
    with args.frontier.open(newline="") as stream:
        frontier={int(r["n"]):float(r["reported_frontier_side"]) for r in csv.DictReader(stream)}
    jobs=[]
    for n in (155,199,232,295,303,332,414,456):
        old=side(p[n])
        target=max(old-.0012,(old+frontier[n])/2)
        assert target<old
        jobs.append((p[n],n,old,target,"none",0,0,args.out))
        jobs.extend((p[n],n,old,target,mode,key,amp,args.out)
                    for mode,key,amp in product(("cluster","diffuse","reflected"),range(4),(.05,.13)))
    with ProcessPoolExecutor(5) as pool, (args.out/"trials.jsonl").open("w") as stream:
        for record in pool.map(run,jobs):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
