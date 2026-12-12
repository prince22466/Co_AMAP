"""Compose four packed rectangles around an independently packed square."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from closure import load,side,relax_contacts
from pilot import half
from refit import checks

def rotated(p,theta):
    c,s=np.cos(theta),np.sin(theta)
    return np.c_[p[:,:2]@np.array([[c,s],[-s,c]]),p[:,2]+theta]

def normalize(p):
    p=p.copy()
    h=half(p[:,2,None])
    p[:,:2]-=(p[:,:2]-h).min(axis=0)
    a,b=(p[:,:2]+h).max(axis=0)
    if a+1e-11<b:
        return normalize(rotated(p,np.pi/2))
    return p,float(max(a,b)),float(b)

def compose(p,a,b,core):
    D=a+b+3e-8
    lower=p.copy()
    pieces=[lower]
    for k in (1,2,3):
        q=lower.copy()
        for _ in range(k):
            q=np.c_[D-q[:,1],q[:,0],q[:,2]+np.pi/2]
        pieces.append(q)
    if len(core):
        core,*_=normalize(core)
        core[:,:2]+=b+1e-8
        pieces.append(core)
    return relax_contacts(np.vstack(pieces))

def grid(n):
    k=math.isqrt(n)
    return np.array([[x+.5,y+.5,0.] for x in range(k) for y in range(k)]).reshape(-1,3)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    p=load(args.baseline)
    old={n:min(side(p[n]) if n in p else math.inf,1+math.isqrt(n-1)) for n in range(1,1001)}
    centers=sorted([(side(q),n) for n,q in p.items()]+[(k,k*k) for k in range(1,32)]+[(0.,0)])
    widths=np.array([L for L,n in centers])
    counts=np.maximum.accumulate([n for _,n in centers])
    wins={}
    states=0
    best_frontier={}
    for n,raw in p.items():
        if n>285: continue
        for theta in np.linspace(0,np.pi/2,91,endpoint=False):
            q=rotated(raw,theta)
            h=half(q[:,2,None])
            xy=q[:,:2]-(q[:,:2]-h).min(axis=0)
            q[:,:2]=xy
            right=(xy+h).max(axis=0)
            masks=[np.ones(len(q),bool)]
            for dx in (0.,.20,.50,1.,1.5):
                for dy in (0.,.20,.50,1.,1.5):
                    if dx or dy:
                        masks.append(((xy+h)<=right-[dx,dy]+1e-10).all(axis=1))
            for mask in masks:
                if not mask.any():continue
                patch,a,b=normalize(q[mask])
                D=a+b+3e-8
                if D>33.:continue
                C=max(0.,a-b+1e-8)
                k=counts[np.searchsorted(widths,C,side="right")-1]
                cap=int(4*len(patch)+k)
                states+=1
                for target in (65,75,94,163,219,242,250,282,309,318,456,738):
                    if cap>=target and D<best_frontier.get(target,math.inf):
                        best_frontier[target]=D
                start=max(1,int(math.floor((D-1.)**2))+1)
                for m in range(start,min(1000,cap)+1):
                    if D<old[m]-2e-7 and (m not in wins or D<wins[m][0]):
                        wins[m]=(D,n,float(theta),int(k),patch,a,b)
    result=dict(states=states,geometric_wins=len(wins),frontier=best_frontier,offers=[])
    for m,(D,n,angle,k,patch,a,b) in sorted(wins.items()):
        max_core=a-b+1e-8
        core=p[k] if k in p and side(p[k])<=max_core else grid(k)
        q=compose(patch,a,b,core)[:m]
        proof=checks(q)
        if all(r["side"] is not None and float(r["side"])<old[m]-1e-8 for r in proof.values()):
            with (args.output/f"offer_{m}.csv").open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,row in enumerate(q):
                    writer.writerow([m*(m-1)//2+i,m,i,*[format(u,".16g") for u in row]])
            result["offers"].append(dict(n=m,donor=n,angle=angle,core=k,estimated_side=D,v20=proof))
    (args.output/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
