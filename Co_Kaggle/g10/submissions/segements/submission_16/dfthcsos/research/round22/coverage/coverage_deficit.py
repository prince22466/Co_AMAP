"""Measure which missing fixed FeMoCo entries demand broader orbital support."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from decoded_support import exact_support
from quantized_pursuit import read_target


def degree(keys, mass, n):
    # Each entry contributes its mass once per distinct physical index.
    out=np.bincount(keys[0],mass,minlength=n)
    for i,k in enumerate(keys[1:],1):
        m=np.all(keys[:i]!=k[None,:],axis=0)
        out+=np.bincount(k[m],mass[m],minlength=n)
    return out


def pooled_stats(t,pair,support,steps):
    rows=support[...,pair.i] & support[...,pair.j]
    groups=np.any(rows,axis=1)
    pooled=np.any(groups,axis=0)
    full=np.zeros(t.shape,dtype=bool)
    for g in groups:
        full |= g[:,None] & g[None,:]
    rr,cc=np.where(~full & (t!=0.0))
    miss=t[rr,cc]**2
    newlabels=(~pooled[rr]).astype(np.int8)+(~pooled[cc]).astype(np.int8)
    keys=np.array([pair.i[rr],pair.j[rr],pair.i[cc],pair.j[cc]],dtype=np.int16)
    per=degree(keys,miss,pair.n)
    total=float(miss.sum())
    min_energy=total-.02**2
    cumulative=np.cumsum(np.sort(per)[::-1])
    count=int(np.searchsorted(cumulative,min_energy,side='left')+1) if min_energy>0 else 0
    trace=[]
    keep=np.ones(len(miss),dtype=bool)
    for _ in range(steps):
        d=degree(keys[:,keep],miss[keep],pair.n)
        select=int(np.argmax(d))
        if d[select]<=0: break
        keep &= ~np.any(keys==select,axis=0)
        trace.append(dict(orbital=select,covered_Ha_squared=float(d[select]),
                          remaining_floor_Ha=float(np.sqrt(miss[keep].sum()))))
    return dict(group_entries=int(full.sum()), nonzero_missing_entries=len(miss),
                group_floor_Ha=np.sqrt(total), missing_Ha_squared_by_absent_labels=[
                    float(miss[newlabels==z].sum()) for z in range(3)],
                optimistic_minimum_touched_orbitals=count, degree_Ha_squared=per.tolist(),
                greedy_ideal_repair_trace=trace)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("archives",type=Path,nargs="+");p.add_argument("--steps",type=int,default=10)
    q=p.parse_args()
    t,pair,edges=read_target(q.s14)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    result={"s14_sha256":sha(q.s14),"cases":[]}
    for path in q.archives:
        with np.load(path,allow_pickle=False) as d:
            n=pair.n
            r,b,c=d["w"].shape
            support=exact_support(d["actual"][n:],edges,int(d["bits"])).reshape(r,b,n)
        row=pooled_stats(t,pair,support,q.steps)
        row.update(archive=path.parent.name,shape=[r,b,c],sha256=sha(path))
        result["cases"].append(row)
        print(path.name,row["group_floor_Ha"],row["missing_Ha_squared_by_absent_labels"],row["optimistic_minimum_touched_orbitals"],row["greedy_ideal_repair_trace"],flush=True)
    q.out.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
