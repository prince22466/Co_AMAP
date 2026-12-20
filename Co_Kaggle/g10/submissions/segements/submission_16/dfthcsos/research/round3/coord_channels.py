"""Globally refit compact FeMoCo channel subspaces on frozen quantized orbitals."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs, passes_accuracy
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors, evaluate_dfthc_angle_words


def top_psd(matrix, rank, active):
    matrix = 0.5*(matrix+matrix.T)
    matrix[~active,:]=0
    matrix[:,~active]=0
    eig, vec = np.linalg.eigh(matrix)
    factors = vec[:,-rank:] * np.sqrt(np.maximum(eig[-rank:],0))
    factors[~active,:]=0
    return factors


def offset_chart(native):
    norm=np.linalg.norm(native)
    axis=native/norm if norm else np.eye(len(native))[0]
    return np.linalg.qr(axis[:,None],mode="complete")[0] * np.sign(axis @ np.linalg.qr(axis[:,None],mode="complete")[0][:,0])


def screen(source, bits, channels, sweeps, output):
    inputs=load_inputs(source)
    with np.load(source,allow_pickle=False) as data:
        raw = {k:data[k] for k in data.files}
    words, tree = raw["angle_words"],raw["tree_edges"]
    w,native = inputs.w,inputs.W
    r,b,c = w.shape
    n=inputs.num_orbitals
    if not all(2<=k<=min(b,c) for k in channels):
        raise ValueError("Invalid channel sweep")
    u = reconstruct_u_vectors(words/(1<<(bits-1)),tree)[n:].reshape(r,b,n)
    i,j = np.tril_indices(n)
    diag = i==j
    scale = np.where(diag,1.0,np.sqrt(2.0))
    f = u[:,:,i]*u[:,:,j]*scale
    p=len(i)
    chart = np.array([offset_chart(row) for row in native])
    wn=w@chart
    offset=(native[:,None,:]@chart).reshape(r,c)[:,0]
    if np.max(np.abs((native[:,None,:]@chart).reshape(r,c)[:,1:]))>1e-11:
        raise ArithmeticError("Native offset did not rotate to one channel")
    anchor = np.einsum("rb,rbp->rp",wn[:,:,0],f)
    ref = inputs.ref["tei"][i[:,None],j[:,None],i[None,:],j[None,:]].astype(float)
    shift=inputs.S[i,j]
    ref+=0.5*(shift[:,None]*diag+diag[:,None]*shift)
    ref*=scale[:,None]*scale
    target=ref-anchor.T@anchor
    del ref
    target_norm=float(np.square(target).sum())
    U,s,Q=np.linalg.svd(f,full_matrices=False)
    active=s>s[:,:1]*1e-8
    Q[~active,:]=0
    flat=Q.reshape(r*b,p)
    weighted=(flat@target).reshape(r,b,p)
    B=weighted@Q.swapaxes(1,2)
    del weighted
    K=(flat@flat.T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
    KT=K.swapaxes(2,3)
    del flat
    Y=U.swapaxes(1,2)@wn[:,:,1:]*s[:,:,None]
    C=Y@Y.swapaxes(1,2)
    report=[]
    for k in sorted(set(channels),reverse=True):
        F=np.array([top_psd(C[g],k-1,active[g]) for g in range(r)])
        C=F@F.swapaxes(1,2)
        res=B.copy()
        for h in range(r):
            res-=K[:,h] @ C[h] @ KT[:,h]
        def e2():
            return float(np.sqrt(max(0.,target_norm-np.sum(C*(B+res)))))
        scores=[e2()]
        for t in range(sweeps):
            for g in range(r):
                new=top_psd(res[g]+C[g],k-1,active[g])
                delta=C[g]-new@new.T
                res+= K[:,g]@delta@KT[:,g]
                F[g]=new
                C[g]=new@new.T
            scores.append(e2())
            print(json.dumps({"channels":k,"sweep":t+1,"error_2_ha":scores[-1]}),flush=True)
        recovered=U@np.divide(F,s[:,:,None],out=np.zeros_like(F),where=active[:,:,None])
        neww=np.concatenate((wn[:,:,:1],recovered),axis=2)
        newoff=np.zeros((r,k))
        newoff[:,0]=offset
        out={**raw,"W":neww,"H2_I":newoff+neww.sum(axis=1)}
        metrics=evaluate_dfthc_angle_words(words,neww,newoff,inputs.S,inputs.beta_1,
                inputs.ref,brot=bits,tree_edges=tree,energy_upper=inputs.energy_upper)
        if abs(metrics["error_2"]-scores[-1])>5e-8:
            raise ArithmeticError("Coordinate estimate differs from exact verifier residual")
        label="numerical_pass" if passes_accuracy(metrics) else "diagnostic_reject"
        filename=f"{label}-c{k}.npz"
        with (output/filename).open("xb") as file:
            np.savez_compressed(file,**out)
        row={"shape":[r,b,k],"brot":bits,"numeric_gate":label,"metrics":metrics,
             "candidate":filename,"error_trajectory":scores}
        report.append(row)
        print(json.dumps(row),flush=True)
        (output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        # Warm-start the next smaller geometry from the current PSD solution.
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bits",type=int,required=True)
    p.add_argument("--channels",type=int,nargs="+",required=True)
    p.add_argument("--sweeps",type=int,default=5)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    screen(a.source,a.bits,a.channels,a.sweeps,a.out)
