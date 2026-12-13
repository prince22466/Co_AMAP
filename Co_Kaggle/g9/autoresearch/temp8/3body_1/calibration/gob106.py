"""Generate Göbel's 109-square topology and test independent three-tile cuts."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from pilot import center,half
from refit import checks,refit
from relax import relax

GATE=10.823460047538225
S13=10.822908044132856

def gobel_general(a,b):
    if not a-1<b/math.sqrt(2)<a+1:
        raise ValueError("outside the triangular-corner construction range")
    s=a+1+b/math.sqrt(2)
    root=math.sqrt(.5)
    v=np.arange(b)-(b-1)/2.
    p=[((x-y)*root,(x+y)*root,math.pi/4) for x,y in product(v,v)]
    for i,j in product(range(a),repeat=2):
        if i+j>=a:continue
        x,y=i+.5-s/2,j+.5-s/2
        for _ in range(4):
            p.append((x,y,0.))
            x,y=-y,x
    q=np.array(p)
    q[:,:2]*=1+1e-10
    return q

def choose(p,preset,key):
    rng=np.random.default_rng(key+933)
    x,y,a=p.T
    h=half(a)
    motif=np.abs(np.sin(2*a))>.1
    rad=np.maximum(abs(x),abs(y))+h
    corner=abs(x)+abs(y)
    if preset=="seam":
        pairs=np.abs((p[:,None,:2]-p[None,:,:2])).max(axis=2)
        peers=(pairs<=1.50)&(motif[:,None]!=motif)
        value=peers.sum(axis=1)+.01*rad
    elif preset=="outer":
        value=rad+.25*rng.uniform(size=len(p))
    elif preset=="center":
        value=-corner+motif
    else:
        value=rng.uniform(size=len(p))
    order=np.argsort(value)[::-1]
    result=[]
    for i in order:
        if all(np.linalg.norm(p[i,:2]-p[j,:2])>1.3 for j in result):
            result.append(int(i))
        if len(result)==3:break
    return result

def run(item):
    p,preset,key,out=item
    removed=choose(p,preset,key)
    q=np.delete(p,removed,axis=0)
    rng=np.random.default_rng(2781+key)
    if key:
        q+=rng.normal(0,.028,q.shape)
    residuals=[]
    fits=[]
    for L in (10.951,10.914,10.87,GATE):
        q,ov,w=relax(center(q,L),L,1000,.32,.25)
        residuals.append(dict(side=L,violation=max(ov,w)))
        if L not in (10.87,GATE):continue
        r=refit(center(q,10.951),10.951,.15)
        if r is None:continue
        cert=checks(r[1])
        sides=[c["side"] for c in cert.values()]
        if any(s is None for s in sides):continue
        value=max(float(s) for s in sides)
        fits.append(dict(target=L,side=value))
        if value<S13-2e-7:
            dst=out/f"offer_{preset}_{key}_{L}.csv"
            with dst.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,p in enumerate(r[1]):
                    writer.writerow([106*105//2+i,106,i,*[format(u,".16g") for u in p]])
    return dict(preset=preset,key=key,removed=removed,stages=residuals,certified=fits)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    p=parser.parse_args()
    p.out.mkdir()
    seed=gobel_general(5,7)
    control=checks(seed)
    assert len(seed)==109 and all(c["reason"]=="ok" for c in control.values())
    specs=[(seed,s,i,p.out) for s,i in product(("seam","outer","center","random"),range(10))]
    with ProcessPoolExecutor(5) as pool, (p.out/"trials.jsonl").open("w") as stream:
        for record in pool.map(run,specs):
            print(json.dumps(record),file=stream,flush=True)
    (p.out/"control.json").write_text(json.dumps(control,indent=2)+"\n")

if __name__=="__main__":
    main()
