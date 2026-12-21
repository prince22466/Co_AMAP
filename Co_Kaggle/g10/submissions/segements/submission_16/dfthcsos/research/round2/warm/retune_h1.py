"""Refit the native SOS identity offset separately from the fixed shift.

The FeMoCo electron integrals, fixed S and beta, and two-body projector
coefficients stay unchanged. A convex native offset refit changes the
SOS decomposition and requires re-encoding the true resulting one-body basis.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize

from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words,reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import load_reference,check_fcidump
from merge_probe import N,feature,unpack
from deepen import angles

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("packed",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--target-gap",type=float,default=3.9655)
    parser.add_argument("--bits",type=int,default=12)
    a=parser.parse_args()
    if a.target_gap <= 3.925:
        raise ValueError("Keep independent numerical margin to the SOS gap floor")
    source=np.load(a.source,allow_pickle=False)
    packed=np.load(a.packed,allow_pickle=False)
    w=source['W'].astype(np.float64)
    native=source['H2_I'].astype(np.float64)-w.sum(axis=1)
    words=source["angle_words"]
    edges=source["tree_edges"]
    vectors=reconstruct_u_vectors(words/2**(a.bits-1),edges)
    u=feature(vectors[N:]).reshape(*w.shape[:2],-1)
    X=np.einsum("rbc,rbp->rcp",w,u).reshape(-1,u.shape[-1])
    S=packed["S"]; beta=float(packed["beta"]); ecore=float(packed["ecore"])
    frozen=packed["one"]-.5*113*S+beta*np.eye(N)
    gap_const=-22140.27335-ecore+113*beta
    initialW=native.ravel()
    def evaluate(vals):
        operator=frozen-unpack(vals@X)
        eig,vec=np.linalg.eigh(operator)
        negative=eig<0.0
        v=vec[:,negative]
        packed_proj=feature(v.T).sum(axis=0)
        val=gap_const-2*eig[negative].sum()+.5*np.dot(vals,vals)
        grad=2*(X@packed_proj)+vals
        return float(val),grad
    initial=float(evaluate(initialW)[0])
    optimum=minimize(evaluate,initialW,jac=True,method="L-BFGS-B",
                    options={"maxiter":90,"gtol":1e-8,"ftol":1e-12})
    minimum=float(optimum.fun)
    if initial<=a.target_gap:
        frac=0.0
    elif minimum>a.target_gap:
        frac=1.0
    else:
        frac=brentq(lambda p: evaluate(initialW+p*(optimum.x-initialW))[0]-a.target_gap,0.,1.,xtol=1e-13)
    nowW=initialW+frac*(optimum.x-initialW)
    h1=frozen-unpack(nowW@X)
    _,vectors=np.linalg.eigh(h1)
    final=words.copy()
    final[:N]=angles(vectors.T,edges,a.bits)
    native=nowW.reshape(native.shape)
    ref=load_reference(check_fcidump())
    metrics=evaluate_dfthc_angle_words(final,w,native,S,beta,ref,
        brot=a.bits,tree_edges=edges,energy_upper=-22140.27335)
    if metrics["error_1"]>.020 or metrics["error_2"]>.020 or metrics["Lambda"]<=49.         or metrics["E_gap"]<=3.914898 or not metrics["gap_in_domain"]:
        raise ValueError(f"Retune failed the official word-level requirements: {metrics}")
    with a.out.open("xb") as file:
        np.savez_compressed(file,U=source["U"],W=w,H2_I=native+w.sum(axis=1),
            H1_I=source["H1_I"],Hsym_lower=source["Hsym_lower"],tree_edges=edges,angle_words=final)
    print(json.dumps({"source_gap":initial,"minimized_gap":minimum,"offset_step":float(np.linalg.norm(nowW-initialW)),"search_steps":int(optimum.nit),"metrics":metrics},indent=2))
if __name__=="__main__":
    main()
