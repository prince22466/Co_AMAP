"""Repair chemistry of the pinned FeMoCo b10 lookup without changing locked parity."""
from pathlib import Path
import argparse, json
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment
from gap_aware_lattice import GapTracker
from ninth_plane import static_t, assert_constraints, digest, say, STEP
from angle_screen import Problem
from dfthcsos.verify import evaluate_words,passes_accuracy
SHA="270df9227862ab24509cfb9dd3b83023dbe5d0d03a4089b4fb54e0f16544ffef"

def error_one(u,h,stats):
    eig,vec=stats[-2:]
    i,j=linear_sum_assignment(np.abs(u@vec),maximize=True)
    hh=u.T@(eig[j,None]*u)
    return float(np.linalg.norm(hh-h))

def propose(st,g,k,blocked,step_scale,native_only=False):
    # The locked lookup properties involve odd bits only, so even moves are
    # allowed anywhere; odd moves need both columns of every lock unchanged.
    candidates=[]; words = st if isinstance(st,np.ndarray) else st.words
    cols=np.arange(words.shape[1])
    for delta in (1,-1,2,-2):
        a=(words+delta)%1024
        legal=(a < 256) | (a >= 768)
        if abs(delta)==1: legal[:,blocked]=False
        if native_only and abs(delta)>1: continue
        model=g*delta*STEP+k*(delta*STEP)**2*step_scale
        with np.errstate(over="raise"):
            model=np.where(legal,model,np.inf)
        which=np.argmin(model,axis=1)
        candidates.append((model[np.arange(len(which)),which],cols[which],delta))
    cost=np.stack([x[0] for x in candidates],axis=1)
    c=np.stack([x[1] for x in candidates],axis=1)
    j=cost.argmin(axis=1); i=np.arange(len(j))
    order=np.argsort(cost[i,j],kind="stable")
    use=order[cost[order,j[order]]<0]
    return use,c[use,j[use]],np.array([x[2] for x in candidates])[j[use]]

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("source",type=Path);a.add_argument("receipt",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--steps",type=int,default=44)
    a.add_argument("--repair-steps",type=int,default=28)
    a.add_argument("--cap",type=float,default=.0199)
    q=a.parse_args()
    prior=json.loads(q.receipt.read_text())["selected"]
    sha=digest(q.source)
    if sha!=SHA or sha!=prior["sha256"]: raise ValueError("Wrong pinned nine-plane source")
    p=Problem(q.source); n=p.n; e=p.data["tree_edges"]; w=p.data["angle_words"].copy()
    full=prior["full"]; partial=prior["retained_partial"]
    assert_constraints(w,full,partial)
    locked=sorted({z for a in full+partial for z in a[:2]})
    tracker=GapTracker(p,e,w[n:],10); st=tracker.st
    one=p.vectors(w[:n],e,10)
    stored=evaluate_words(p.inputs,w,e,10)
    assert abs(stored["error_1"]-error_one(one,tracker.h,tracker.stats))<1e-10
    rc=stored["lambda_eff"]*(8480+2*sum(static_t(w)))*681
    best=(rc,None); chem_best=(stored["error_2"],None)
    say(phase="source",sha256=sha,metrics=stored,locked_columns=locked,static_score=rc)
    for it in range(q.steps):
        g,c,l=tracker.grad()
        repairing=(it<q.repair_steps or st.cost2>q.cap**2)
        choices=(0.,) if repairing else (1.2e-5,4e-6,0.)
        new=None
        for weight,cscale in product(choices,(1.,.5)):
            order,cols,ds=propose(st,g+l*weight,c,locked,cscale)
            for k in sorted({min(x,len(order)) for x in (160,96,48,24,12,6,3,1)},reverse=True):
                if not k: break
                t=tracker.trial(order[:k],cols[:k],ds[:k])
                delta,_,h,stat=t
                raw,gap,eff=stat[:3]
                if not (raw>49 and gap>3.914898 and np.isfinite(eff)):continue
                if repairing or not weight:
                    if delta>=-1e-14:continue
                elif st.cost2+delta>q.cap**2 or eff>=tracker.stats[2]-1e-8:continue
                e1=error_one(one,h,stat)
                if e1>.0199:continue
                new=(t,k,weight,e1)
                break
            if new is not None:break
        if new is None:break
        t,k,weight,e1=new; tracker.apply(t)
        if it%6==0 or it+1==q.steps:
            w[n:]=st.words
            assert_constraints(w,full,partial)
            tforward=static_t(w)
            eff=tracker.stats[2]
            value=eff*(8480+2*sum(tforward))*681
            e2=float(np.sqrt(st.cost2))
            say(phase="repair" if repairing else "cost",step=it+1,rows=k,weight=weight,
                e1=e1,e2=e2,lambda_eff=eff,forward_t=sum(tforward),static_score=value)
            if value<best[0] and e2<=q.cap:
                best=(value,w.copy())
            if e2<chem_best[0]:chem_best=(e2,w.copy())
    candidate=best[1] if best[1] is not None else chem_best[1]
    if candidate is None:
        say(phase="reject",reason="No improvement in bounded run")
        return
    assert_constraints(candidate,full,partial)
    exact=evaluate_words(p.inputs,candidate,e,10)
    if not passes_accuracy(exact): raise ArithmeticError(exact)
    tforward=static_t(candidate)
    v=exact["lambda_eff"]*(8480+2*sum(tforward))*681
    data=p.data|dict(U=p.vectors(candidate[n:],e,10).reshape(p.w.shape[:2]+(n,)),angle_words=candidate)
    with q.out.open("xb") as h:
        np.savez_compressed(h,**data)
    say(phase="best",metrics=exact,full=full,retained_partial=partial,archive=q.out.name,
        sha256=digest(q.out),angular_t=tforward,forward_t=sum(tforward),static_score=v,
        improves_static=bool(v<rc),verified_circuit=False)
if __name__=="__main__":main()
