"""Balanced regrouping of quantized FeMoCo Veronese atoms, with exact PSD refits."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sparse_shape import pair_target
from coord_channels import top_psd
from tensor_geometry import load


def group_score(target,f,r,b,c,partition,steps):
    j=partition.reshape(r,b)
    _,s,q=np.linalg.svd(f[j],full_matrices=False)
    active=s>s[:,:1]*1e-8
    q[~active]=0
    qf=q.reshape(r*b,-1)
    B=(qf@target).reshape(r,b,-1)@q.swapaxes(1,2)
    K=(qf@qf.T).reshape(r,b,r,b).transpose(0,2,1,3)
    KT=K.swapaxes(2,3)
    C=np.zeros_like(B)
    res=B.copy()
    norm2=float(np.square(target).sum())
    scores=[]
    for _ in range(steps):
        for g in range(r):
            newfact=top_psd(res[g]+C[g],min(c,b),active[g])
            new=newfact@newfact.T
            res+=K[:,g]@(C[g]-new)@KT[:,g]
            C[g]=new
        scores.append(float(np.sqrt(max(0.,norm2-np.sum(C*(B+res))))))
    # Every solver arm has the same number of sweeps; reject if this
    # diagnostic fails to agree with the exact packed tensor after fitting.
    fit=np.einsum("rbp,rbc,rcq->pq",q,C,q,optimize=True)
    err=float(np.linalg.norm(target-fit))
    if abs(err-scores[-1])>5e-8:
        raise ArithmeticError("Projected residual differs from direct rebuild")
    return scores


def balanced(emb,r,b,initial,sweeps=15):
    cent=initial.copy()
    old=None
    for _ in range(sweeps):
        slot=np.repeat(np.arange(r),b)
        idx,dst=linear_sum_assignment(cdist(emb,cent,"sqeuclidean")[:,slot])
        groups=np.zeros(len(emb),int)
        groups[idx]=slot[dst]
        if old is not None and np.array_equal(old,groups):
            break
        cent=np.array([emb[groups==g].mean(axis=0) for g in range(r)])
        old=groups
    return np.argsort(groups,kind="stable")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sweeps",type=int,default=10)
    a=p.parse_args()
    u,w=load(a.seed)
    r,b,c=w.shape
    t,_,n,_=pair_target()
    i,j=np.tril_indices(n)
    v=u.reshape(-1,n)
    v=v/np.linalg.norm(v,axis=1,keepdims=True)
    f=v[:,i]*v[:,j]*np.where(i==j,1,np.sqrt(2.))
    uf,s,vf=np.linalg.svd(f,full_matrices=False)
    good=s>s[0]*1e-10
    q=vf[good]
    h=q@t@q.T
    z,zv=np.linalg.eigh(0.5*(h+h.T))
    fac=(uf[:,good]/s[good]) @ (zv*np.sqrt(np.maximum(z,0)))
    k=fac@fac.T
    # Largest interactions in the ungrouped fit suggest which fixed atoms
    # should share a block. This graph is a heuristic, not the objective.
    scale=np.sqrt(np.maximum(np.diag(k),1e-12))
    graph=np.abs(k)/scale[:,None]/scale
    np.fill_diagonal(graph,0.)
    deg=np.sqrt(np.maximum(graph.sum(axis=1),1e-12))
    _,ev=np.linalg.eigh(graph/deg[:,None]/deg)
    emb=ev[:,-r:]
    emb=emb/np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-12)
    rng=np.random.default_rng(32891)
    partitions=[("original",np.arange(r*b))]
    for m in range(4):
        seeds=emb.reshape(r,b,-1).mean(axis=1) if m==0 else emb[rng.choice(r*b,r,replace=False)]
        groups=balanced(emb,r,b,seeds)
        if not np.array_equal(np.sort(groups),np.arange(r*b)):
            raise ArithmeticError("Grouping dropped or copied atoms")
        partitions.append((f"balanced-{m}",groups))
    rows=[]
    for label,groups in partitions:
        e=group_score(t,f,r,b,c,groups,a.sweeps)
        row={"arm":label,"e2_ha":e[-1],"trajectory_ha":e,"partition":groups.tolist()}
        rows.append(row)
        print(label,e[-1],flush=True)
    with a.out.open("x",encoding="utf-8") as file:
        json.dump({"scope":"Fixed original quantized atoms, grouping only; no one-body or circuit score.",
                   "shape":[r,b,c],"tested":rows},file,indent=2);file.write("\n")


if __name__=="__main__":
    main()
