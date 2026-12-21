"""Undo arbitrary orientation of a full-C covariance reconditioning.

The new, fitted covariance is not reverted. The exact same fitted physics
is merely expressed in the prefit channel gauge, useful before L1 tuning.
"""
import argparse,json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words,reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import check_fcidump,load_reference
from merge_probe import N,feature

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before",type=Path);p.add_argument("refit",type=Path)
    p.add_argument("packed",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--brot",type=int,default=11)
    a=p.parse_args()
    base=np.load(a.before,allow_pickle=False);cand=np.load(a.refit,allow_pickle=False)
    packed=np.load(a.packed,allow_pickle=False)
    wb=base["H2_I"]; w0=base["W"]
    nc,nb,cc=w0.shape
    if cand["W"].shape!=w0.shape or not np.array_equal(cand["angle_words"],base["angle_words"]):
        raise ValueError("This inverse gauge applies only to original-width refits at the same words")
    v=reconstruct_u_vectors(base["angle_words"]/2**(a.brot-1),base["tree_edges"])
    f=feature(v[N:]).reshape(nc,nb,-1)
    x=np.einsum("rbc,rbp->rcp",w0,f)
    native=wb-w0.sum(axis=1)
    P=np.empty((nc,cc,cc))
    for k in range(nc):
        Q=np.linalg.qr(native[k,:,None],mode="complete")[0]
        u,_,_=np.linalg.svd(Q[:,1:].T@x[k],full_matrices=False)
        P[k,:,0]=Q[:,0]
        P[k,:,1:]=Q[:,1:]@u
    w=np.einsum("rbj,rij->rbi",cand["W"],P)
    h2=np.einsum("rj,rij->ri",cand["H2_I"],P)
    metrics=evaluate_dfthc_angle_words(cand["angle_words"],w,h2-w.sum(axis=1),packed["S"],
        float(packed["beta"]),load_reference(check_fcidump()),brot=a.brot,
        tree_edges=cand["tree_edges"],energy_upper=-22140.27335)
    if metrics["error_1"]>.02 or metrics["error_2"]>.02 or metrics["E_gap"]<=3.914898         or metrics["Lambda"]<=49. or not metrics["gap_in_domain"]:
        raise ArithmeticError(f"Orthogonal restore unexpectedly violates word-level thresholds {metrics}")
    with a.output.open("xb") as file:
        np.savez_compressed(file,W=w,H2_I=h2,**{k:cand[k] for k in ("angle_words","U","tree_edges","H1_I","Hsym_lower")})
    print(json.dumps(metrics,indent=2))
if __name__=="__main__":
    main()
