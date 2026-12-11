"""Rewire a shared strip by enforcing vertical separation across four former row edges."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from chain309 import chains
from pilot import center,half
from refit import refit,checks
from relax import relax

def trial(item):
    p, paths, col, stagger, direction, forced, out, alternating = item
    vi=np.array([row[col+idx*stagger] for idx,row in enumerate(paths)])
    vj=np.array([row[col+idx*stagger+1] for idx,row in enumerate(paths)])
    seam_x=p[np.r_[vi,vj],0].mean()
    dx=p[:,0]-seam_x
    # Tent-shaped displacement near the shared strip, with a different
    # vertical offset on each side. All four row gaps are rebuilt together.
    weights=np.maximum(0.,1-np.abs(dx)/3.2)*np.maximum(0.,1-p[:,1]/7.)
    q=p.copy()
    pattern=np.where((np.floor(p[:,1]).astype(int)%2)==0,1,-1) if alternating else 1
    q[:,1]+=direction*.70*np.sign(dx)*weights*pattern
    q[:,0]+=.16*np.sin(p[:,1]*np.pi/2)*weights
    signed=direction*(-1)**np.arange(len(vi)) if alternating else np.full(len(vi),direction)
    x,_,_=relax(q,18.002,950,.82,.30,vertical_joins=(vi,vj,signed) if forced else None)
    gap=signed*(x[vj,1]-x[vi,1])-half(x[vi,2])-half(x[vj,2])
    # Free the altered layout at a tighter target and compare the chance of
    # a breakthrough with the same perturbation but no enforced rewiring.
    z,o,w=relax(center(x,17.99975),17.99975,1100,.44,.28)
    side=refit(center(z,18.05),18.05,.20)
    g=signed*(z[vj,1]-z[vi,1])-half(z[vi,2])-half(z[vj,2])
    row={"col":col,"stagger":stagger,"direction":direction,"forced":forced,
         "switched_after_stage_one":int(np.count_nonzero(gap>=-5e-4)),
         "switched_after_release":int(np.count_nonzero(g>=-5e-4)),
         "overlap":o,"wall":w,"lp_side":None if side is None else side[0],
         "longest_near_horizontal_chain":chains(side[1] if side is not None else z)[0]}
    if side is not None and side[0]<18.0:
        row["v20"]=checks(side[1])
        if all(r["side"] is not None and float(r["side"])<18 for r in row["v20"].values()):
            np.save(out.parent/f"offer_{col}_{stagger}_{direction}_{forced}.npy",side[1])
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("starts",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--alternating",action="store_true")
    args=parser.parse_args()
    p=center(np.load(args.starts/"trial_073.npy"),17.99975)
    q,_,_=relax(p,17.99975,1500,.30)
    side,p=refit(center(q,18.05),18.05,.18)
    _,paths=chains(p)
    paths.sort(key=lambda ids:p[ids,1].mean())
    assert len(paths)==4
    params=list(product([3,7,11],[0,1],[-1,1],[False,True]))
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(trial,[(p,paths,*item,args.output,args.alternating) for item in params]))
    args.output.write_text(json.dumps({"starting_lp_side":side,"alternating":args.alternating,"pairs":len(params)//2,"trials":rows},indent=2)+"\n")

if __name__=="__main__":
    main()
