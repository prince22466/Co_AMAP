"""Diagnose and perturb the four horizontal wall chains in the n=309 pilot."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pilot import center
from refit import refit, checks
from relax import relax

def chains(p,axis=0):
    ij=cKDTree(p[:,:2]).query_pairs(1.5,output_type='ndarray')
    d=p[ij[:,1],:2]-p[ij[:,0],:2]
    near_axis=np.abs(np.remainder(p[:,2]+np.pi/4,np.pi/2)-np.pi/4)
    keep=(np.abs(np.abs(d[:,axis])-1)<.01)&(np.abs(d[:,1-axis])<.95)&(near_axis[ij].max(axis=1)<.025)
    dp=np.ones(len(p),int)
    before=np.full(len(p),-1)
    edges={}
    for i,j in ij[keep]:
        if p[i,axis]>p[j,axis]:
            i,j=j,i
        edges.setdefault(i,[]).append(j)
    for i in np.argsort(p[:,axis]):
        for j in edges.get(i,[]):
            if dp[j]<dp[i]+1:
                dp[j]=dp[i]+1
                before[j]=i
    result=[]
    for end in np.where(dp>=18)[0]:
        path=[]
        j=end
        while j>=0:
            path.append(int(j))
            j=before[j]
        result.append(path[::-1])
    return int(dp.max()),result

def trial(item):
    p,paths,col,angle,yshift,hold=item
    q=p.copy()
    fixed={}
    for i,path in enumerate(paths):
        ix=path[col%len(path)]
        q[ix,2]+=angle*(-1)**i
        q[ix,1]+=yshift*(-1)**i
        if hold:
            fixed[ix]=float(q[ix,2])
    fitted,overlap,wall=relax(center(q,17.99975),17.99975,1100,.30,.32,fixed)
    lp=refit(center(fitted,18.05),18.05,.18)
    row={"col":col,"angle":angle,"y_shift":yshift,"held_angles":hold,"overlap":overlap,"wall":wall,
         "lp_side":None if lp is None else lp[0]}
    if lp is not None and lp[0]<18.0:
        row["v20"]=checks(lp[1])
        if all(r["side"] is not None and float(r["side"])<18 for r in row["v20"].values()):
            row["offers_verified"] = True
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("starts",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    p=center(np.load(args.starts/"trial_073.npy"),17.99975)
    q,_,_=relax(p,17.99975,1500,.30)
    side,p=refit(center(q,18.05),18.05,.18)
    horizontal,paths=chains(p)
    vertical,_=chains(p,1)
    jobs=[(p,paths,*param) for param in product([1,4,8,12,16],[.09,.22,.33],[0.,.10],[False,True])]
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(trial,jobs))
    report={"baseline_lp_side":side,"longest_horizontal":horizontal,"longest_vertical":vertical,
            "horizontal_chains":len(paths),"trials":rows}
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print({k:v for k,v in report.items() if k!="trials"})
    print(min(rows,key=lambda r:r["lp_side"] or 99))

if __name__=="__main__":
    main()
