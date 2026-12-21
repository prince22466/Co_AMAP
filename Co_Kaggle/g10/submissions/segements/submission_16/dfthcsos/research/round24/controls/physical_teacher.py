"""Independently distill each R19 FeMoCo group through mobile physical rays.

All 65 groups retain the same teacher channels. Upper/lower figures for this
per-channel teacher regression are not lower bounds on competition E2.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from quantized_pursuit import quantize, read_target
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from trim_witness import SEED_SHA, projection
import hashlib


def fit(rows, teacher, pair):
    design = pair.feature(rows)
    coef = np.linalg.lstsq(design.T, teacher.T,rcond=1.e-11)[0].T
    residual = coef @ design - teacher
    return coef, residual, float(norm(residual)**2)


def mobility(init, target, pair, iters):
    rows = init.copy()
    coef, resid, val = fit(rows,target,pair)
    trace = [val]
    for _ in range(iters):
        a = pair.unpack(coef.T@resid)
        grad=4*np.einsum("bij,bj->bi",a,rows)
        grad-=np.sum(grad*rows,axis=1)[:,None]*rows
        scale=norm(grad)/np.sqrt(len(rows))
        if scale<1.e-13:
            break
        for step in (.24,.12,.06,.03,.015,.0075,.00375):
            trial=rows-step*grad/scale
            trial/=np.linalg.norm(trial,axis=1)[:,None]
            nc, nr, nv=fit(trial,target,pair)
            if nv<val-1.e-13:
                rows,coef,resid,val=trial,nc,nr,nv
                trace.append(val)
                break
        else:
            break
    return rows,coef,trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("selection",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--B",type=int,default=16,choices=(16,24,32))
    p.add_argument("--iterations",type=int,default=16)
    a=p.parse_args()
    assert hashlib.sha256(a.seed.read_bytes()).hexdigest()==SEED_SHA
    raw=json.loads(a.selection.read_text())
    target,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False)); w=d["W"].astype(float)
    r,b,c=w.shape; words=d["angle_words"]; edges=d["tree_edges"]
    u=reconstruct_u_vectors(words[76:]/512,edges).reshape(r,b,pair.n)
    x=w.transpose(0,2,1)@pair.feature(u)
    inds=next(v["indices"] for v in raw["shapes"]
        if v["selector"]=="weighted_volume" and v["B"]==a.B)
    fact=dict(start=[], mobile=[], rounded=[], physical_floor_squared=[])
    controls=[]
    for g,idx in enumerate(inds):
        ug=u[g,idx]; tx=x[g]
        m=pair.unpack(tx)
        pgram=np.einsum("cpq,crq->pr",m,m)
        s=eigh(pgram,eigvals_only=True,check_finite=False)
        lower=max(0.,float(np.sum(s[:-a.B])))
        start,_,loss0=fit(ug,tx,pair)
        mobile,coef,trace=mobility(ug,tx,pair,a.iterations)
        assert lower<=trace[-1]+1.e-9 and trace[-1]<=loss0+1.e-9
        _,rounded=quantize(mobile,edges,10)
        rounded_c,_,lossr=fit(rounded,tx,pair)
        for tag,rep in (("start",start@pair.feature(ug)),
                        ("mobile",coef@pair.feature(mobile)),
                        ("rounded",rounded_c@pair.feature(rounded)),
                        ("physical_floor_squared",lower)):
            fact[tag].append(rep)
        controls.append(dict(group=g,loss_initial_sq=loss0,loss_continuous_sq=trace[-1],
            loss_rounded_sq=lossr,physical_subspace_teacher_floor_sq=lower,
            accepted_moves=len(trace)-1))
        if g%10==0:print("group",g,controls[-1],flush=True)
    summ={}
    for tag in ("start","mobile","rounded"):
        m=np.asarray(fact[tag]).reshape(r*c,-1)
        summ[tag]=dict(teacher_regression_error_Ha=norm(x.reshape(r*c,-1)-m),
                       E2_word_or_continuous_Ha=norm(target-m.T@m))
    summ["physical_subspace_teacher_floor_Ha"]=np.sqrt(sum(fact["physical_floor_squared"]))
    a.out.write_text(json.dumps(dict(seed_sha256=SEED_SHA,B=a.B,iterations=a.iterations,
        model=summ,groups=controls),indent=2)+"\n")
    print(summ,flush=True)

if __name__=="__main__":
    main()
