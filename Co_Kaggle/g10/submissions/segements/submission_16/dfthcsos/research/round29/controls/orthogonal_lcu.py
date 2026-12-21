"""Lossless orthogonal refinement of fixed electronic FeMoCo channel blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, polar, qr
from dfthcsos.verify import load_inputs, evaluate_words
from lcu_rotate import rotate


def objective(f):
    return float(np.square(np.abs(f).sum(axis=0)).sum()/4)


def smooth(f, q, tau, only=False):
    a=f@q
    rho=np.hypot(a,tau)
    n=rho.sum(axis=0)
    val=float(n@n/4)
    if only:return val
    fq=f.T@((a/rho)*(.5*n))
    qtg=q.T@fq
    return val, fq-q@((qtg+qtg.T)*.5)


def refine(f, q0, stages, inner):
    q=q0.copy()
    scale=max(float(np.sqrt(np.mean(f*f))),1.e-12)
    stride=1./max(np.linalg.norm(f)**2,1.e-12)
    best=q.copy();cost=objective(f@best)
    for r in stages:
        tau=r*scale
        for i in range(inner):
            now,g=smooth(f,q,tau)
            ng=float(np.vdot(g,g))
            if ng<1.e-22:break
            old=stride
            for j in range(24):
                cand=polar(q-stride*g)[0]
                z=smooth(f,cand,tau,only=True)
                if z<=now-.08*stride*ng:
                    q=cand
                    new=objective(f@q)
                    if new<cost:
                        best=q.copy();cost=new
                    stride*=1.25
                    break
                stride*=.5
            else:
                stride=old
                break
    return best,cost


def test():
    f=np.random.default_rng(3282).normal(size=(14,4))
    q=np.eye(4);v,g=smooth(f,q,.015)
    rr=np.random.default_rng(323).normal(size=(4,4));dr=rr-rr.T
    eps=1.e-6
    a=smooth(f,polar(q+eps*dr)[0],.015,only=True)
    b=smooth(f,polar(q-eps*dr)[0],.015,only=True)
    np.testing.assert_allclose((a-b)/(2*eps),np.vdot(dr,g),rtol=3.e-7,atol=1.e-8)
    q,opt=refine(f,q,(.05,.01),35)
    assert opt<=objective(f)
    np.testing.assert_allclose(q.T@q,np.eye(4),rtol=0.,atol=3.e-14)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("lookup",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--steps",type=int,default=80)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    test()
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    card=json.loads(a.lookup.read_text())
    assert card["archive_sha256"]==sha(a.archive) and card["checks"]>0
    d=dict(np.load(a.archive,allow_pickle=False));W=d["W"]; n=W.shape[-1]
    F=np.concatenate((W,d["H2_I"][:,None,:]),axis=1)
    w0,off,history=rotate(W,d["H2_I"]-W.sum(axis=1),3,7625)
    matched=np.concatenate((w0,(off+w0.sum(axis=1))[:,None,:]),axis=1)
    rng=np.random.default_rng(196)
    stages=(.12,.035,.01,.003)
    arms=[]; G=F.copy()
    for i,f in enumerate(F):
        h=f.T@f
        # Compare identity and a deterministic global polar coordinate
        # change, not choices of signs or labels in the reported verifier.
        _, e=eigh(h,check_finite=False)
        anchors=qr(f.T,pivoting=True,mode="economic",check_finite=False)[0]
        if anchors.shape!=(n,n): raise RuntimeError(anchors.shape)
        reset=polar(np.eye(n)+.20*rng.normal(size=(n,n)))[0]
        tried={}
        for tag,l,q0 in (("current",f,np.eye(n)),("stationary-pairs",matched[i],np.eye(n)),
                         ("spectral",f,e),("physical-qr",f,anchors),("randomized",f,reset)):
            q,score=refine(l,q0,stages,a.steps)
            tried[tag]=(score,l@q)
        k=min(tried,key=lambda tag:tried[tag][0]); u=tried[k][1]
        if objective(matched[i])<objective(u):
            u=matched[i];k="untouched-jacobi"
        G[i]=u
        np.testing.assert_allclose(G[i]@G[i].T,f@f.T,rtol=2.e-12,atol=1.e-12)
        arms.append(dict(group=i,winner=k,before_H2=objective(f),matched_H2=objective(matched[i]),
                         tried={key:x[0] for key,x in tried.items()},after_H2=objective(u)))
    def audit(h,path):
        w=h[:,:-1].copy()
        art=d|dict(W=w,w=w,H2_I=h[:,-1].copy())
        np.savez_compressed(path,**art)
        m=evaluate_words(load_inputs(path),d["angle_words"],d["tree_edges"],int(d["bits"]))
        return m
    old=evaluate_words(load_inputs(a.archive),d["angle_words"],d["tree_edges"],int(d["bits"]))
    dest=a.out/"chart.npz"; m=audit(G,dest); ref=audit(matched,a.out/"matched-jacobi.npz")
    for x in (ref,m):
        for k in ("error_1","error_2","E_gap"):
            assert abs(x[k]-old[k])<=3.e-9,(k,old[k],x[k])
    assert m["Lambda"]<=ref["Lambda"]+1.e-9<=old["Lambda"]+2.e-9
    res=card["exact_resource_api"];tq=res["toffoli"]*res["qubits"]
    rec=dict(archive_sha256=sha(a.archive),final_archive_sha256=sha(dest),lookup_receipt_sha256=sha(a.lookup),
             known_answer_test="central difference and polar orthogonality PASS",
             maximum_augmented_row_gram_drift=float(np.max(np.abs(G@G.transpose(0,2,1)-F@F.transpose(0,2,1)))),
             E1_E2_gap_preserved=True, unchanged_angle_words=True, billed_TQ=tq,
             exact_Word_metrics=dict(initial=old,matched_pairs=ref,refined=m),
             pre_rejection_cost={k:z["lambda_eff"]*tq for k,z in zip(("initial","matched_pairs","refined"),(old,ref,m))},
             initial_H2=sum(objective(f) for f in F),matched_H2=sum(objective(f) for f in matched),
             refined_H2=sum(objective(f) for f in G),pair_trajectory=history,groups=arms,
             scope="Same exact lookup word table, official word kernel and held T,Q. E2 fails; not a full official acceptance.")
    (a.out/"receipt.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec["pre_rejection_cost"],flush=True)

if __name__=="__main__":
    main()
