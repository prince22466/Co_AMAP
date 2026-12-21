"""Global target-spectral pivot selection with per-group quotas on R19 FeMoCo."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from trim_witness import projection


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("rows",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    target,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False)); raw=json.loads(a.rows.read_text())
    w=d["W"].astype(float); r,b,c=w.shape; words=d["angle_words"]
    u=reconstruct_u_vectors(words[76:]/512,d["tree_edges"])
    f=pair.feature(u)
    x=w.transpose(0,2,1)@f.reshape(r,b,-1)
    n=len(target)
    ev,vec=eigh(target,subset_by_index=(n-450,n-1),check_finite=False)
    assert ev.min()>0.
    proj=f@vec
    f=f.reshape(r,b,-1)
    recs=[]
    for label,eta,power in (("coverage",0.,0.),("spectral",.01,.5),("tail_balanced",.10,.20)):
        # Score words in weighted molecular pair space using the *complete*
        # candidate bank. QR pivot picks novel rows; the unweighted floor is
        # only evaluated afterward. eta controls ordinary-space coverage.
        z=proj*(((ev/ev[-1])**power)[None,:])
        if eta:
            z=np.column_stack((z,eta*f.reshape(r*b,-1)))
        perm=qr(z.T,mode="r",pivoting=True,check_finite=False)[1]
        sorted_idx=np.asarray([[i%b for i in perm if i//b==g] for g in range(r)])
        for k in (24,32,40,44):
            idx=np.sort(sorted_idx[:,:k],axis=1)
            picked=f[np.arange(r)[:,None],idx]
            lo=projection(target,picked.reshape(r*k,-1))
            sx=[]
            for g in range(r):
                mix=np.linalg.lstsq(picked[g].T,x[g].T,rcond=1.e-12)[0]
                sx.append(mix.T@picked[g])
            xx=np.asarray(sx).reshape(r*c,-1);err=norm(target-xx.T@xx)
            rec=dict(label=label,eta=eta,eigenvalue_power=power,B=k,
                relaxation=lo,group_local_teacher_fit_Ha=err,indices=idx.tolist())
            recs.append(rec)
            print(label,k,lo["lower_Ha"],err,flush=True)
    a.out.write_text(json.dumps(dict(seed_sha256=raw["artifact_sha256"],
        fixed_target_sha256=raw["target_sha256"],top_eigenvectors=450,
        gate_Ha=0.020,records=recs),indent=2)+"\n")

if __name__=="__main__":
    main()
