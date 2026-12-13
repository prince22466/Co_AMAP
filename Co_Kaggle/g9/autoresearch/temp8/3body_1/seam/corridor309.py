"""Empty a corridor in S13 n=308 and refill using independent grid phases."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from pilot import center,filter_fixed,pose,solve,valid_box
from refit import checks,refit
from relax import relax

def refill(job):
    base, bound, cut, skew, width, reach, kind, output, seconds = job
    # Cut a complete corridor through the bottom rows, not a local move of
    # their existing tiles. Compare the same cut with and without new grids.
    slope=skew
    def mask(s,expand=0.):
        x,y=s[:,:2].T
        return (y<reach+expand)&(np.abs(x-cut-slope*y)<width+expand)
    inset=mask(base)
    original,fixed=base[inset],base[~inset]
    options=[original]
    # Reuse actual placements and become independent of the old row phases.
    if kind=="free":
        root=np.array([cut,0.])
        xx=np.arange(-int(width+reach*abs(skew)+4),int(width+reach*abs(skew)+4)+1)
        yy=np.arange(-6,int(reach)+5)
        mesh=np.array(list(product(xx,yy)),float)
        for angle in [0.,-.16,.16,-.32,.32,-.52,.52,np.pi/4]:
            c,s=np.cos(angle),np.sin(angle)
            rot=np.array([[c,s],[-s,c]])
            for px,py in product([0.,1/3,2/3],repeat=2):
                coords=(mesh+[px,py])@rot+root
                points=np.c_[coords,np.full(len(mesh),angle)]
                options.append(points[mask(points,.24)])
    for dx,dy,dtheta in product([-.12,0,.12],[-.20,0,.20],[-.12,0,.12]):
        if dx or dy or dtheta:
            points=original+[dx,dy,dtheta]
            options.append(points[mask(points,.24)])
    p=np.concatenate(options)
    p=p[valid_box(p,bound,0.)]
    _,keep=np.unique(np.round(p,8),axis=0,return_index=True)
    p=filter_fixed(p[np.sort(keep)],fixed,0.)
    # Ask for one extra site over the count originally removed.
    target=len(original)+1
    status,fit,edges,nc=solve(p,target,seconds,0.,original,"sat") if len(p) else (2,None,0,0)
    result={"cut":cut,"skew":skew,"width":width,"reach":reach,"mode":kind,
            "fixed":len(fixed),"removed":len(original),"candidate_sites":len(p),
            "edges":edges,"clique_bound":nc,"status":status}
    if fit is not None:
        layout=np.r_[fixed,fit]
        tests=checks(layout)
        # Numerical search admits a tiny tolerance; fix it before promoting.
        if not all(c["side"] is not None and float(c["side"])<bound for c in tests.values()):
            q,_,_=relax(center(layout,bound),bound,1000,.18)
            l=refit(center(q,bound),bound-1e-8,.15)
            if l is not None:
                layout=l[1]
                tests=checks(layout)
        result["v20"]=tests
        if all(c["side"] is not None and float(c["side"])<bound for c in tests.values()):
            name=f"offer_{cut}_{skew}_{width}_{reach}_{kind}.csv"
            with (output/name).open("w",newline="") as stream:
                w=csv.writer(stream); w.writerow(["id","n","square_id","x","y","angle"])
                n=len(layout)
                w.writerows([n*(n-1)//2+i,n,i,*map(lambda x:format(x,".16g"),p)]
                            for i,p in enumerate(layout))
            result["offer"]=name
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--seconds",type=float,default=1)
    args=parser.parse_args()
    args.output.mkdir()
    bound=17.9998
    base=center(pose(args.anchor,308),bound)
    assert len(base)==308 and valid_box(base,bound,0.).all()
    parameters=list(product([3.5,6.5,9.0,12.0,14.5],[-.20,0.,.20],[1.45,2.4],[5.3,8.4],["local","free"]))
    jobs=[(base,bound,*v,args.output,args.seconds) for v in parameters]
    with ProcessPoolExecutor(args.workers) as pool, (args.output/"trials.jsonl").open("w") as stream:
        for record in pool.map(refill,jobs):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
