"""Recombine mobile donor layouts by exact maximum independent sets in their bipartite overlap graph."""
import argparse
import csv
from collections import defaultdict,deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from pilot import center,half,margin,valid_box
from refit import checks,refit

def load(path):
    layouts=defaultdict(list)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            n=int(r["n"])
            if 220<=n<=241:
                layouts[n].append([float(r[k]) for k in ("x","y","angle")])
    return {n:np.array(p) for n,p in layouts.items() if len(p)==n}

def selection(p,q,slack):
    """König's theorem: cover by alternating paths from unmatched left nodes."""
    near=cKDTree(p[:,:2]).sparse_distance_matrix(cKDTree(q[:,:2]),math.sqrt(2),output_type="ndarray")
    i,j=near["i"],near["j"]
    clashes=margin(p[i],q[j]) < -slack-2e-8
    i,j=i[clashes],j[clashes]
    g=coo_matrix((np.ones(len(i),np.int8),(i,j)),shape=(len(p),len(q))).tocsr()
    left=maximum_bipartite_matching(g,perm_type="column")
    right=np.full(len(q),-1)
    right[left[left>=0]]=np.flatnonzero(left>=0)
    reach_l=left<0
    reach_r=np.zeros(len(q),bool)
    work=deque(np.flatnonzero(reach_l))
    while work:
        u=work.popleft()
        for v in g.indices[g.indptr[u]:g.indptr[u+1]]:
            if v!=left[u] and not reach_r[v]:
                reach_r[v]=True
                u2=right[v]
                if u2>=0 and not reach_l[u2]:
                    reach_l[u2]=True
                    work.append(u2)
    assert np.count_nonzero(reach_l)+np.count_nonzero(~reach_r)==len(p)+len(q)-np.count_nonzero(left>=0)
    assert not np.any(reach_l[i]&~reach_r[j])
    return np.r_[p[reach_l],q[~reach_r]],int(np.count_nonzero(reach_l))

def rotate(p,angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.c_[p[:,:2]@np.array([[c,s],[-s,c]]),p[:,2]+angle]

def run(job):
    n,m,left,right,L=job
    best={s:([],None) for s in (0.,.025,.075)}
    tested=0
    for a,b,mirror,dx,dy in product((0.,-.017,.017),(0.,-.034,.034),(0,1,2,4),(-.39,0.,.39),(-.39,0.,.39)):
        p=center(rotate(left,a),L,shift=(-dx/2,-dy/2))
        q=center(rotate(right,b),L,shift=(dx/2,dy/2),reflect=mirror)
        p=p[valid_box(p,L,0.)]
        q=q[valid_box(q,L,0.)]
        for s in best:
            layout,k=selection(p,q,s)
            metrics=(len(layout),min(k,len(layout)-k))
            old=best[s][0]
            if not old or metrics>tuple(old[:2]):
                best[s]=([*metrics,a,b,mirror,dx,dy],layout)
        tested+=1
    return n,m,tested,best

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir()
    p=load(args.baseline)
    L=15.9997
    jobs=[(n,m,p[n],p[m],L) for n,m in product([240,241],[226,228,234,238,240,241])]
    report=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for n,m,trials,best in pool.map(run,jobs):
            row=dict(left=n,right=m,transforms=trials,best={})
            for slack,(metric,layout) in best.items():
                entry={"count":metric[0],"minority_donor_count":metric[1],"parameter_set":metric[2:]}
                if len(layout)>=242:
                    np.save(args.output/f"seed_{n}_{m}_{slack}.npy",layout)
                    if slack==0:
                        l=refit(center(layout,L),L,.12)
                        if l is not None:
                            check=checks(l[1])
                            entry["v20"]=check
                            if all(r["side"] is not None and float(r["side"])<16 for r in check.values()):
                                dst=args.output/f"offer_{n}_{m}.csv"
                                with dst.open("w",newline="") as dst_stream:
                                    w=csv.writer(dst_stream)
                                    w.writerow(["id","n","square_id","x","y","angle"])
                                    k=len(layout)
                                    w.writerows([k*(k-1)//2+i,k,i,*[format(x,".16g") for x in q]]
                                                for i,q in enumerate(l[1]))
                                entry["offer"]=dst.name
                row["best"][str(slack)]=entry
            report.append(row)
    (args.output/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
