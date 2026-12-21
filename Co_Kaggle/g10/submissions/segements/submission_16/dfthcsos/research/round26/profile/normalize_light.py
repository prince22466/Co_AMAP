"""Fit physical FeMoCo offsets once, without repeated full-tensor diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from scipy.optimize import minimize, linear_sum_assignment
from quantized_pursuit import PairBasis,quantize
from dfthcsos.verify import load_inputs
from teacher_union import costs
from lcu_rotate import rotate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("receipt",type=Path)
    p.add_argument("arm");p.add_argument("out",type=Path)
    a=p.parse_args()
    peek=json.loads(a.receipt.read_text())["arms"][a.arm]
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert hs(a.archive)==peek["output_sha256"]
    d=dict(np.load(a.archive,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    r,b,c=w.shape; n=u.shape[-1]; f=PairBasis(n)
    e=d["tree_edges"];bits=int(d["bits"])
    inp=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),Hsym_lower=np.zeros(n*(n+1)//2)))
    ref=inp.ref
    hh0=ref["oei"]-0.5*np.einsum("prrq->pq",ref["tei"])-0.5*ref["electrons"]*inp.S+inp.beta_1*np.eye(n)
    const=inp.energy_upper-ref["ecore"]+ref["electrons"]*inp.beta_1
    del ref,inp
    pack=lambda m:m[...,f.i,f.j]*f.d
    hh=pack(hh0)
    phys=f.feature(u)
    xx=(w.transpose(0,2,1)@phys).reshape(r*c,-1)
    records=[]
    offset=np.zeros(r*c)
    for tau in (.012,.003,.00075,.0002):
        def fn(v):
            vals,vec=eigh(f.unpack(hh-v@xx),check_finite=False)
            rd=np.hypot(vals,tau)
            WT=(1.-vals/rd)*.5
            P=(vec*WT)@vec.T
            return float(const+np.sum(rd-vals)+.5*(v@v)), v+2*xx@pack(P)
        sol=minimize(fn,offset,method="L-BFGS-B",jac=True,
                   options=dict(maxiter=120,gtol=1.e-9,ftol=1.e-13))
        offset=sol.x.copy()
        rec=dict(tau=tau,objective=sol.fun,gradient_norm=norm(sol.jac),iterations=sol.nit)
        records.append(rec);print(rec,flush=True)
    hh1=hh-offset@xx
    vals,vec=eigh(f.unpack(hh1),check_finite=False)
    first,ov=quantize(vec.T,e,bits)
    rows,cols=linear_sum_assignment(-np.abs(ov@vec))
    mvals=np.empty(n);mvals[rows]=vals[cols]
    delta_e1=norm(hh1-mvals@f.feature(ov))
    w1,o1,replay=rotate(w,offset.reshape(r,c),3,7625)
    yy=(w1.transpose(0,2,1)@phys).reshape(r*c,-1)
    gd=norm(xx.T@xx-yy.T@yy)
    hd=norm(offset@xx-o1.ravel()@yy)
    assert gd<1.e-10 and hd<1.e-10
    assert abs(norm(offset)-norm(o1))<1.e-11
    gap=float(const+np.sum(np.abs(vals)-vals)+.5*np.square(o1).sum())
    raw=float(np.sum(np.abs(vals))+.25*np.square(np.abs(w1).sum(axis=1)+np.abs(o1+w1.sum(axis=1))).sum())
    assert raw>49 and 0<gap<2.*raw
    eff=float(np.sqrt(gap*(2*raw-gap)))
    words=np.concatenate((first,tab[n:]))
    price=costs(words,(r,b,c),bits)[0]
    doc=dict(archive_sha256=hs(a.archive),
        reconstructed_Gram_drift_Ha=gd,one_body_contraction_drift_Ha=hd,
        offset_fit=records,channel_rotation=replay,prepared_e1_Ha=delta_e1,held_e2_Ha=peek["E2_Ha"],
        lambda_eff=eff,raw_lambda=raw,gap_Ha=gap,resources=[price],
        conditional_pre_rejection_cost=eff*price["total_T"]*price["total_Q"],
        scope="Direct physical preparation with the pinned reference and held decoded E2. Separate unchanged score-kernel and exact emitted lookup replay required.")
    a.out.mkdir(parents=True,exist_ok=False)
    path=a.out/"chart.npz"
    np.savez_compressed(path,bits=bits,actual=words,u=u,w=w1,tree_edges=e,
                       angle_words=words,U=u,W=w1,H2_I=o1+w1.sum(axis=1),
                       H1_I=np.array(0.),Hsym_lower=np.zeros(n*(n+1)//2))
    doc["optimized_archive_sha256"]=hs(path)
    (a.out/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(doc,flush=True)

if __name__=="__main__":
    main()
