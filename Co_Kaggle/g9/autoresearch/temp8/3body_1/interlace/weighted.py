"""Count-matched MILP selection favoring seams with smaller remaining overlap."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import hashlib
import math
from pathlib import Path
import warnings
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from mobile import load,rotate,selection
from pilot import center,margin,valid_box
from polish_mobile import trim
from refit import checks,refit
from relax import relax

def select(p,q,k,limit,seconds,order=2):
    # For soft contacts z >= left + right - 1; penalize z.
    near=cKDTree(p[:,:2]).sparse_distance_matrix(cKDTree(q[:,:2]),math.sqrt(2),output_type="ndarray")
    i,j=near["i"],near["j"]
    depth=-margin(p[i],q[j])
    relevant=depth>2e-8
    i,j,depth=i[relevant],j[relevant]+len(p),depth[relevant]
    hard=depth>limit+2e-8
    soft=np.flatnonzero(~hard)
    num=len(p)+len(q)
    ids=np.arange(len(i))
    rows=np.r_[ids,ids,soft,np.full(num,len(i))]
    cols=np.r_[i,j,num+np.arange(len(soft)),np.arange(num)]
    data=np.r_[np.ones(2*len(i)),-np.ones(len(soft)),np.ones(num)]
    graph=coo_matrix((data,(rows,cols)),shape=(len(i)+1,num+len(soft))).tocsc()
    obj=np.r_[np.zeros(num),1000*depth[soft]**order]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected")
        r=milp(obj,integrality=np.r_[np.ones(num),np.zeros(len(soft))],
               bounds=Bounds(0,1),constraints=LinearConstraint(graph,np.r_[np.full(len(i),-np.inf),k],np.r_[np.ones(len(i)),k]),
               options={"time_limit":seconds,"threads":1,"mip_rel_gap":0.0})
    chosen=None if r.x is None else r.x[:num]>.5
    if chosen is None or chosen.sum()!=k or (chosen[i[hard]] & chosen[j[hard]]).any():
        return int(r.status),None
    return int(r.status),np.r_[p,q][chosen]

def geometry(job):
    pair,p,q,slack,k,params,seconds,mode,out=job
    a,b,mirror,dx,dy=params
    L=15.9997
    p=center(rotate(p,a),L,shift=(-dx/2,-dy/2))
    q=center(rotate(q,b),L,shift=(dx/2,dy/2),reflect=mirror)
    p=p[valid_box(p,L,0.)]
    q=q[valid_box(q,L,0.)]
    if mode:
        flag,pose=select(p,q,k,slack,seconds)
    else:
        pose,_=selection(p,q,slack)
        pose=trim(pose,k,np.random.default_rng(42)) if len(pose)>=k else None
        flag=None
    info={"pair":pair,"slack":slack,"n":k,"params":params,"weighted":mode,"status":flag}
    if pose is None:
        return info
    i,j=cKDTree(pose[:,:2]).query_pairs(math.sqrt(2),output_type="ndarray").T
    depth=np.maximum(0,-margin(pose[i],pose[j]))
    info.update(F=float(depth@depth),max_start_overlap=float(depth.max(initial=0)))
    target=15.99975
    x,o,w=relax(center(pose,target),target,1400,.30,.23)
    l=refit(center(x,16.),16.-1e-8,.15)
    info.update(overlap=o,wall=w,lp=None if l is None else l[0])
    if l is not None:
        proof=checks(l[1])
        info["v20"]=proof
        if all(r["side"] is not None and float(r["side"])<16 for r in proof.values()):
            key=hashlib.sha256(repr(params).encode()).hexdigest()[:10]
            dst=out/f"offer_{pair[0]}_{pair[1]}_{k}_{slack}_{mode}_{key}.csv"
            with dst.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,q in enumerate(l[1]):
                    writer.writerow([k*(k-1)//2+i,k,i,*[format(u,".16g") for u in q]])
            info["offer"]=dst.name
    return info

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("unweighted_receipt",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--neighbors",type=float,help="Magnitude of unscreened diagonally opposed offsets around old winners.")
    args=parser.parse_args()
    args.output.mkdir()
    d=load(args.baseline)
    old=json.loads(args.unweighted_receipt.read_text())
    jobs=[]
    for row in old:
        pair=[row["left"],row["right"]]
        for s in ("0.025","0.075"):
            for k,mode in product((242,246),(False,True)):
                if row["best"][s]["count"]>=k:
                    params=row["best"][s]["parameter_set"]
                    if args.neighbors:
                        translate=[params[:3]+[params[3]+d,params[4]-d] for d in (-args.neighbors,args.neighbors)]
                    else:
                        translate=[params]
                    jobs.extend((pair,d[pair[0]],d[pair[1]],float(s),k,t,1.7,mode,args.output) for t in translate)
    with ProcessPoolExecutor(4) as pool, (args.output/"trials.jsonl").open("w") as stream:
        for record in pool.map(geometry,jobs):
            print(json.dumps(record),file=stream,flush=True)

if __name__=="__main__":
    main()
