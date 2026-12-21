"""Refit the FeMoCo identity offsets while retaining the two-body approximation."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
from dfthcsos.verify import load_inputs, evaluate_words, passes_accuracy
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from scipy.optimize import brentq

# A physical SOS slack floor, well inside the submitted verifier gates.
GAP_BUFFER = 0.025102
GAP_GATE = 3.914898


def quantize(v, edges, bits):
    x = v.copy()
    words = np.empty((len(x),len(edges)), np.int64)
    for k in range(len(edges)-1,-1,-1):
        p,c=edges[k]
        a,b=x[:,p].copy(),x[:,c].copy()
        words[:,k]=np.rint(np.arctan2(b,a)/np.pi*(1<<(bits-1))).astype(np.int64)%(1<<bits)
        x[:,p]=np.hypot(a,b)
        x[:,c]=0.
    if not np.allclose(x[:,0],1.,rtol=0,atol=1e-11):
        raise ArithmeticError("Angle encoder did not collapse a unit vector")
    return words


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--brot",type=int,required=True)
    parser.add_argument("--receipt",type=Path,required=True)
    a=parser.parse_args()
    inputs=load_inputs(a.source)
    with np.load(a.source,allow_pickle=False) as archive:
        arrays={k:archive[k].copy() for k in archive.files}
    n=inputs.num_orbitals
    tree,words=arrays["tree_edges"],arrays["angle_words"]
    u=reconstruct_u_vectors(words/(1<<(a.brot-1)),tree)[n:].reshape(*inputs.w.shape[:2],n)
    native=inputs.W
    coeff=np.einsum("rbc,rc->rb",inputs.w,native)
    h2_contraction=np.einsum("rb,rbp,rbq->pq",coeff,u,u,optimize=True)
    const=inputs.ref["h1_thc"]-.5*inputs.ref["electrons"]*inputs.S+inputs.beta_1*np.eye(n)
    w_sum=inputs.w.sum(axis=1)
    w_l1=np.abs(inputs.w).sum(axis=1)

    def estimate(scale, eigvec=False):
        mat=const-scale*h2_contraction
        ev,v=(np.linalg.eigh(mat) if eigvec else (np.linalg.eigvalsh(mat),None))
        lambda1=np.abs(ev).sum()
        offsets=scale*native+w_sum
        l=float(lambda1+.25*np.square(np.abs(offsets)+w_l1).sum())
        gap=float(inputs.energy_upper-inputs.ref["ecore"]+inputs.ref["electrons"]*inputs.beta_1
                  +lambda1-ev.sum()+.5*scale**2*np.square(native).sum())
        le=(float(np.sqrt(gap*(2*l-gap))) if 0<gap<2*l else None)
        return {"scale":float(scale),"E_gap":gap,"Lambda":l,"lambda_eff":le},v

    def gap_res(scale):
        return estimate(scale)[0]["E_gap"]-(GAP_GATE+GAP_BUFFER)

    grid=np.linspace(.97,1.03,193)
    scales={1.0, *map(float,grid)}
    for lo,hi in zip(grid[:-1],grid[1:]):
        if gap_res(lo)*gap_res(hi)<0:
            s=brentq(gap_res,lo,hi,xtol=1e-15)
            scales.update((s, s-1e-9, s+1e-9))
    rows=[estimate(x)[0] for x in sorted(scales)]
    admissible=[r for r in rows if r["E_gap"]>=GAP_GATE+GAP_BUFFER and
                r["Lambda"]>49 and r["lambda_eff"] is not None]
    admissible.sort(key=lambda r:r["lambda_eff"])
    original=evaluate_words(inputs,words,brot=a.brot,tree_edges=tree)
    signature={k:arrays[k].copy() for k in ("angle_words","H2_I")}
    tested=[]
    best=None
    for row in admissible[:4]:
        scale=row["scale"]
        test={**arrays}
        orig=signature["angle_words"]
        if scale==1.0:
            metrics=original
        else:
            _,v=estimate(scale,True)
            test["angle_words"]=np.vstack((quantize(v.T,tree,a.brot),orig[n:]))
            test["H2_I"]=scale*native+w_sum
            # Reuse the hash-checked reference already read by load_inputs.
            from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words
            metrics=evaluate_dfthc_angle_words(test["angle_words"],inputs.w,scale*native,
                                             inputs.S,inputs.beta_1,inputs.ref,brot=a.brot,
                                             tree_edges=tree,energy_upper=inputs.energy_upper)
        compatible=passes_accuracy(metrics)
        tested.append({"scale":scale,"passed_numerical_gates":bool(compatible),"metrics":metrics})
        if compatible and abs(metrics["error_2"]-original["error_2"])<1e-10 and (
            best is None or metrics["lambda_eff"]<best["metrics"]["lambda_eff"]
        ):
            best={"scale":scale,"metrics":metrics,"arrays":test}
    receipt={"scope":"FeMoCo word metrics only, not a scored circuit; two-body vectors and coefficients unchanged.",
             "gap_floor_used":GAP_GATE+GAP_BUFFER,"original":original,"trials":tested,"selected":None}
    if best and best["metrics"]["lambda_eff"]<original["lambda_eff"]:
        with a.output.open("xb") as f: np.savez_compressed(f,**best["arrays"])
        receipt["selected"]={k:v for k,v in best.items() if k!="arrays"}
    with a.receipt.open("x", encoding="utf-8") as f:
        json.dump(receipt,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(receipt,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
