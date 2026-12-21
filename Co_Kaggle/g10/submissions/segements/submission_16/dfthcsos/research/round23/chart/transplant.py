"""Whole-group transplantation screen for newly made FeMoCo bridge charts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from quantized_pursuit import read_target
from unlock_sixth import bill, official, sha

def make_chart(u):
    l,s,q=np.linalg.svd(u,full_matrices=False)
    keep=s>max(s[0]*2e-10,1e-14)
    return (l[:,keep]/s[keep]),q[keep]

def choose(h,q,x,j,d,cap):
    pr=x@q.T
    z=pr[j]
    h0=h-np.einsum('rci,rcj->ij',pr,pr,optimize=True)+z.T@z
    vals,vec=eigh((h0+h0.T)*.5,check_finite=False)
    live=np.flatnonzero(vals>0)[-cap:]
    vec=vec[:,live]*np.sqrt(vals[live])
    W=np.zeros((len(d),cap))
    W[:,:len(live)]=d@vec
    return float(np.sum(vals[live]**2)),W

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("s14",type=Path);q.add_argument("seed",type=Path);q.add_argument("out",type=Path)
    q.add_argument("charts",nargs="+",type=Path);a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,tree=read_target(a.s14)
    with np.load(a.seed,allow_pickle=False) as d:G=dict(d)
    f=pair.feature(G["u"]); w=G["w"]; x=w.transpose(0,2,1)@f
    r,b,c=w.shape; n=pair.n
    old=[]
    for i,fi in enumerate(f):
        d,p=make_chart(fi)
        old.append(choose(p@t@p.T,p,x,i,d,c)[0])
    rows=[]
    offers=[]
    for path in a.charts:
        with np.load(path,allow_pickle=False) as d:
            u,word=d["u"],d["actual"][n:].reshape(r,b,-1)
            assert int(d["bits"])==6
            np.testing.assert_array_equal(tree,d["tree_edges"])
        g=pair.feature(u)
        merit=np.zeros((r,r))
        for j,ci in enumerate(g):
            d,p=make_chart(ci)
            h=p@t@p.T
            for i in range(r):
                gain,W=choose(h,p,x,i,d,c)
                merit[i,j]=gain-old[i]
                if gain>old[i]+1.e-10:
                    offers.append((gain-old[i],i,j,word[j],W,path))
        imax,jmax=np.unravel_index(np.argmax(merit),merit.shape)
        row=dict(archive=path.stem,sha256=sha(path),tested=int(merit.size),
                 positive_count=int((merit>1.e-10).sum()),max_squared_gain_over_matched_local_refit=float(merit[imax,jmax]),
                 best_groups=[int(imax),int(jmax)])
        rows.append(row); print(row,flush=True)
    endpoints=[]
    for gain,i,j,new,NW,path in sorted(offers,key=lambda x:x[0],reverse=True)[:8]:
        words=G["actual"].copy(); coeff=w.copy()
        words[n+i*b:n+(i+1)*b]=new; coeff[i]=NW
        e,u=official(words,coeff,pair,tree,b)
        cards=bill(words,w.shape)
        endpoints.append(dict(archive=path.stem,new_E2_Ha=e,group=i,which=j,gain_squared=gain,
                               resources=cards))
        print(endpoints[-1],flush=True)
    rec=dict(target_sha256=sha(a.s14),seed_sha256=sha(a.seed),arms=rows,top_positive=endpoints)
    (a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
if __name__=="__main__":
    main()
