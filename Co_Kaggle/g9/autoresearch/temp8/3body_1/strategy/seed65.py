"""Small targeted refit on the archived n=65 donor, not a new public import."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from closure import load,side
from pilot import center
from refit import checks,refit
from relax import relax

def start(p,amp,mode,key):
    q=p.copy()
    rng=np.random.default_rng(key)
    x,y,a=q.T
    mid=np.max(q[:,:2])/2
    tilted=np.abs(np.sin(2*a))>.1
    if mode=="counter":
        q[tilted,2]+=amp*np.sign(x[tilted]+y[tilted]-2*mid)
        q[~tilted,2]-=amp*.3*np.sign(x[~tilted]-mid)
    elif mode=="hinge":
        q[:,0]+=amp*np.tanh((y-mid)*3)
        q[:,1]+=amp*np.tanh((x-mid)*3)
        q[:,2]+=amp*np.sign(x+y-2*mid)
    elif mode=="local":
        ix=rng.choice(len(q),8,replace=False)
        q[ix,:]+=rng.normal(0,amp,(8,3))
    elif mode=="wave":
        q[:,2]+=amp*np.cos((x-y)*np.pi/2)
        q[:,0]+=amp*np.sin(y*np.pi/2)
    return q

def run(item):
    p,amp,mode,key,L,old=item
    q=start(p,amp,mode,key)
    fit,o,w=relax(center(q,L),L,1000,.22,.30)
    r=refit(center(fit,old),old-2e-8,.11)
    row={"mode":mode,"amplitude":amp,"key":key,"target":L,"overlap":o,"wall":w,
         "lp_side":None if r is None else r[0]}
    if r is not None:
        row["v20"]=checks(r[1])
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    p=load(args.baseline)[65]
    old=side(p)
    jobs=[(p,a,m,i,L,old) for a,m,i,L in product((.024,.075,.16),("counter","hinge","local","wave"),(0,),(old-.001,old-.010))]
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(run,jobs))
    args.out.write_text(json.dumps({"incumbent":old,"trials":rows},indent=2)+"\n")

if __name__=="__main__":
    main()
