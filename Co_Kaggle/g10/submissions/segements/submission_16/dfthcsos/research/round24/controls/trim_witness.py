"""Measure grouped thinning of the pinned, verified FeMoCo R19 orbitals.

The projection screen relaxes grouping, coefficient rank and PSD, while
preserving the chosen rows. This is not a bound for untested row selections.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import qr, norm

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_words, load_inputs
from quantized_pursuit import read_target

SEED_SHA = "8669488ef36f7fcc330e31409faec68005f97cade11333b02ad83d8ae5274415"
CAP = 3355599588.3155375 / (1.851791184745198 + 3.0)


def projection(target, features):
    # Keep every column including rank-deficient directions, an enlargement
    # rather than a numerical cutoff. Check containment and orthogonality.
    if len(features) >= len(target):
        return dict(lower_Ha=0., full_ambient_relaxation=True)
    u = qr(features.T, mode="economic", check_finite=False)[0]
    residue = norm(features.T-u@(u.T@features.T))
    orth = np.max(np.abs(u.T@u-np.eye(u.shape[1])))
    assert max(residue, orth) < 1.e-9
    # ||H-PHP||_F^2 = ||(I-P)H||_F^2 + ||(I-P)HP||_F^2.
    # This avoids subtracting two large nearly equal energies.
    z = target-u@(u.T@target)
    one_side = norm(z)
    full = math.hypot(one_side,norm(z@u))
    slack = 1.e-9*max(1.,norm(target))
    return dict(lower_Ha=max(0.,full-slack),one_side_Ha=one_side,
                basis_columns=u.shape[1], containment_residual=residue,
                orthogonality_max=orth,floating_slack_Ha=slack)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("out",type=Path);a=p.parse_args()
    digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest(a.seed)==SEED_SHA
    target,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False))
    bits=10
    words=d["angle_words"]; edges=d["tree_edges"]; w=d["W"].astype(float)
    r,b,c=w.shape
    vectors=reconstruct_u_vectors(words[76:]/(1<<(bits-1)),edges)
    rows=pair.feature(vectors).reshape(r,b,-1)
    x=w.transpose(0,2,1)@rows
    got=norm(target-x.reshape(r*c,-1).T@x.reshape(r*c,-1))
    e2=evaluate_words(load_inputs(d),words,edges,bits)["error_2"]
    assert abs(got-e2)<1.e-8 and e2<.020
    print("R19 E2 control",got,e2,flush=True)
    importance=np.linalg.norm(w,axis=2)
    orders=dict(magnitude=np.argsort(-importance,axis=1,kind="stable"))
    orders["weighted_volume"]=np.array([
        qr(f.T*strength,mode="r",pivoting=True,check_finite=False)[1]
        for f,strength in zip(rows,importance)])
    orders["random_control"]=np.asarray([rng.permutation(b)
        for rng in [np.random.default_rng(s) for s in range(r)]])
    allrecs=[]
    for new_b in (16,24,32,40,44):
        for label,seq in orders.items():
            idx=np.sort(seq[:,:new_b],axis=1)
            subset=rows[np.arange(r)[:,None],idx]
            sx=[]
            for g in range(r):
                # Optimistic per-group independent fit to R19's ORIGINAL blocks,
                # not a fit to target and not a lower bound. Refitting against H
                # is allowed to be better than this diagnostic.
                coeff=np.linalg.lstsq(subset[g].T,x[g].T,rcond=1.e-12)[0]
                sx.append(coeff.T@subset[g])
            xx=np.asarray(sx).reshape(r*c,-1)
            efit=norm(target-xx.T@xx)
            proj=projection(target,subset.reshape(r*new_b,-1))
            card=dict(selector=label,B=new_b,relaxed_projection=proj,
                      group_local_teacher_fit_Ha=efit,indices=idx.tolist())
            allrecs.append(card)
            print(label,new_b,proj["lower_Ha"],efit,flush=True)
    out=dict(artifact_sha256=SEED_SHA,target_sha256=digest(a.s14),
        goal_cost_cap=CAP, E2_R19_control_Ha=e2,gate_Ha=.02,shapes=allrecs)
    a.out.write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
