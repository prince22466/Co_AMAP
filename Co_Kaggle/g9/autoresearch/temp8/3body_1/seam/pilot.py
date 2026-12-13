"""Finite two-join placement pilot. All chosen placements are unit squares."""
import argparse
import csv
import json
import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

PAD = 2e-8

def pose(path, expected=None):
    with open(path, newline="") as stream:
        return np.array([[float(r[key]) for key in ("x", "y", "angle")] for r in csv.DictReader(stream)
                         if expected is None or int(r["n"]) == expected])

def half(a):
    return (abs(np.cos(a)) + abs(np.sin(a))) / 2

def center(q, side, shift=(0, 0), reflect=0):
    q = q.copy()
    if reflect & 1:
        q[:,0] *= -1; q[:,2] *= -1
    if reflect & 2:
        q[:,1] *= -1; q[:,2] *= -1
    if reflect & 4:
        q[:,:2] = q[:,[1,0]]; q[:,2] *= -1
    h = half(q[:,2,None])
    q[:,:2] += side/2 - ((q[:,:2]+h).max(axis=0)+(q[:,:2]-h).min(axis=0))/2 + shift
    return q

def margin(a, b):
    """Positive iff separated, negative inside overlap."""
    d = a[:,:2]-b[:,:2]
    ca, sa = np.cos(a[:,2]), np.sin(a[:,2])
    cb, sb = np.cos(b[:,2]), np.sin(b[:,2])
    h = half(a[:,2]-b[:,2]) + .5
    return np.maximum.reduce((abs(d[:,0]*ca+d[:,1]*sa),abs(-d[:,0]*sa+d[:,1]*ca),
                              abs(d[:,0]*cb+d[:,1]*sb),abs(-d[:,0]*sb+d[:,1]*cb))) - h

def valid_box(p, length, slack):
    h = half(p[:,2,None])
    return ((p[:,:2]-h >= -slack-PAD) & (p[:,:2]+h <= length+slack+PAD)).all(axis=1)

def filter_fixed(p, anchor, slack):
    pairs = cKDTree(p[:,:2]).sparse_distance_matrix(cKDTree(anchor[:,:2]), math.sqrt(2),
                                                    output_type="ndarray")
    i,j = pairs["i"],pairs["j"]
    blocked = np.unique(i[margin(p[i],anchor[j]) < -slack-PAD])
    keep = np.ones(len(p),bool); keep[blocked]=False
    return p[keep]

def solve(p, need, seconds, slack, original=None, backend="milp"):
    pairs = cKDTree(p[:,:2]).query_pairs(math.sqrt(2), output_type="ndarray")
    i,j=pairs.T
    mask = margin(p[i],p[j]) < -slack-PAD
    i,j=i[mask],j[mask]
    if backend == "sat":
        from autoresearch.temp2.packing_sat import select
        # select() uses spatial cliques based on inscribed disks. Relaxing the
        # conflict threshold reduces that disk separation, so scale centers
        # for the clique builder only; the true graph still comes from SAT
        # separating axes on the unscaled unit squares.
        scale = np.array([1/(1-slack-PAD),1/(1-slack-PAD),1.])
        chosen, status, bound, _, _ = select(p*scale, original*scale, i, j, need, seconds)
        if chosen is not None:
            poses = {tuple(q*scale):q for q in p}
            chosen = np.array([poses[tuple(q)] for q in chosen])
        return {"sat":0, "timeout":1, "unsat":2, "cover_bound":2}[status], chosen, len(i), bound
    cells = np.floor(p[:,:2]/.65).astype(int)
    # Shrink clique cells if overlap is relaxed. All shared-cell centers then
    # lie closer than the inscribed-disk separation implied by slack.
    if slack > 0:
        cells = np.floor(p[:,:2]/(.65*(1-slack))).astype(int)
    _,ids = np.unique(cells, axis=0, return_inverse=True)
    nc=ids.max()+1
    # Intra-cell pair rows are redundant with these valid clique rows.
    mask = ids[i] != ids[j]
    i,j=i[mask],j[mask]
    k=len(i)
    rows=np.r_[np.arange(k),np.arange(k),k+ids,k+nc+np.zeros(len(p),int)]
    cols=np.r_[i,j,np.arange(len(p)),np.arange(len(p))]
    mat=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(k+nc+1,len(p))).tocsc()
    bounds=LinearConstraint(mat,np.r_[np.full(k+nc,-np.inf),need],np.r_[np.ones(k+nc),np.inf])
    # Feasibility at target count; do not call a time limit an infeasibility.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected")
        r=milp(np.zeros(len(p)),integrality=np.ones(len(p)),bounds=Bounds(0,1),constraints=bounds,
           options={"time_limit":seconds, "mip_rel_gap":0.0, "threads":1})
    chosen=None if r.x is None else p[r.x>.5]
    return int(r.status),chosen,k,int(nc)

def voids(base, length):
    """Find spatially distinct low-overlap position/angle starts."""
    t=np.arange(.50,length-.49,.12)
    xy=np.array(list(product(t,t)))
    tree=cKDTree(base[:,:2])
    dist,j=tree.query(xy,k=10)
    xy,j=xy[dist[:,0]>.25],j[dist[:,0]>.25]
    ps=[]
    for a in np.linspace(0,np.pi/2,13)[:-1]:
        p=np.c_[xy,np.full(len(xy),a)]
        g=margin(np.repeat(p,10,axis=0),base[j.ravel()]).reshape(-1,10).min(axis=1)
        for k in np.argsort(g)[-32:]:
            if valid_box(p[k:k+1],length,0)[0]:
                ps.append((float(g[k]),p[k]))
    best=[]
    for gap,p in sorted(ps,key=lambda q:q[0],reverse=True):
        if all(np.linalg.norm(p[:2]-q[:2])>2.25 for _,q in best):
            best.append((gap,p))
    return best[:5]

def trial(job):
    base, donors, n, length, seed, width, direction, radius, slack, seconds, out, backend = job
    gap,local=seed
    u=np.array([1.,direction])/np.sqrt(2)
    v=np.array([-u[1],u[0]])
    def cut(p, extent=0):
        dif=p[:,:2]-local[:2]
        return (abs(dif@u) <= width+extent) & (abs(dif@v) <= radius+extent)
    choose=cut(base)
    middle, fixed=base[choose],base[~choose]
    uvec = np.r_[u,0]
    vvec = np.r_[v,0]
    # The outer pieces are fixed; the middle is rebuilt from independent
    # phases on either side of the pocket, with both interfaces constrained
    # together. Existing centers are always included as a control.
    options = [
        middle, local[None,:],
        *(middle + a*uvec + b*vvec for a,b in product([-.10,0,.10],[-.10,0,.10]) if a or b),
        *(middle + [0,0,a] for a in (-.08,.08)),
    ]
    for pool in donors:
        patch=pool[cut(pool,.18)]
        options.extend([patch,patch+.10*uvec,patch-.10*uvec])
    for step in (.20,):
        d=np.arange(-.50,.501,step)
        options.append(np.array([local+[x,y,a] for x,y,a in product(d,d,[0,-.20,.20])]))
    p=np.concatenate(options)
    p=p[cut(p,.05) & valid_box(p,length,slack)]
    _,ix = np.unique(np.round(p,8),axis=0,return_index=True)
    p=filter_fixed(p[np.sort(ix)],fixed,slack)
    need=n-len(fixed)
    status,fit,edges,nc=(2,None,0,0) if not len(p) else solve(p,need,seconds,slack,middle,backend)
    record={"pocket_margin":gap,"pocket":local.tolist(),"radius":radius,"width":width,
            "direction":direction,"allowed_overlap":slack,"fixed":len(fixed),"needed":need,
            "candidate_sites":len(p),"conflicts":edges,"cell_bound":nc,"status":status,
            "selected":None if fit is None else len(fixed)+len(fit)}
    if fit is not None:
        layout=np.r_[fixed,fit]
        h=half(layout[:,2,None])
        gaps=margin(*[layout[ix] for ix in cKDTree(layout[:,:2]).query_pairs(math.sqrt(2),output_type="ndarray").T])
        record["max_sampled_overlap"]=max(0.,-float(gaps.min(initial=0.)))
        record["bbox"]=float(np.ptp(np.r_[(layout[:,:2]-h),(layout[:,:2]+h)],axis=0).max())
        np.save(out,layout)
        record["layout"]=str(out)
    return record

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n",type=int)
    parser.add_argument("side",type=float)
    parser.add_argument("output",type=Path)
    parser.add_argument("anchor",type=Path)
    parser.add_argument("donors",nargs="*",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seconds",type=float,default=2)
    parser.add_argument("--backend",choices=("sat","milp"),default="sat")
    parser.add_argument("--pockets",type=int,default=5)
    parser.add_argument("--slack",type=float,nargs="+",default=[0.,.025,.060])
    args=parser.parse_args()
    args.output.mkdir()
    base=center(pose(args.anchor),args.side)
    assert len(base)==args.n-1 and valid_box(base,args.side,0).all()
    pools=[center(pose(d),args.side,reflect=r) for d in args.donors for r in (0,1,2,4)]
    options=list(product(voids(base,args.side)[:args.pockets],[2.0,3.0],[-1,1],[4.5,7.0],args.slack))
    jobs=[(base,pools,args.n,args.side,*o,args.seconds,args.output/f"trial_{i:03}.npy",args.backend) for i,o in enumerate(options)]
    with ProcessPoolExecutor(args.workers) as pool, (args.output/"trials.jsonl").open("w") as stream:
        for i,r in enumerate(pool.map(trial,jobs)):
            print(json.dumps({"trial":i,**r}),file=stream,flush=True)
    print(f"{len(jobs)} windows checked")

if __name__=="__main__":
    main()
