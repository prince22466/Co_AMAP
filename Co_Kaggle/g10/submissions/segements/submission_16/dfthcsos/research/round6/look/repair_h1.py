"""One-body polishing on fixed FeMoCo b10 words with all known parity locked."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from angle_screen import Problem
from compact_refine import angle_pullback
from constraint_repair import propose
from gap_aware_lattice import GapTracker
from ninth_plane import static_t,assert_constraints,digest,say
from dfthcsos.verify import evaluate_words,passes_accuracy

def measure(u,h,v,e):
    ii,j=linear_sum_assignment(np.abs(u@v),maximize=True)
    if not np.array_equal(ii,np.arange(len(u))):raise ArithmeticError("Not a permutation")
    eigen=e[j]
    r=u.T@(eigen[:,None]*u)-h
    return float(np.linalg.norm(r)),r,eigen

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("source",type=Path);a.add_argument("log",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--steps",type=int,default=30)
    q=a.parse_args();d=json.loads(q.log.read_text().splitlines()[-1])
    if d["sha256"]!=digest(q.source): raise ValueError("Wrong pinned input")
    f=d["full"]; pt=d["retained_partial"]; locked=sorted({i for a in f+pt for i in a[:2]})
    p=Problem(q.source); n=p.n; e=p.data["tree_edges"]; w=p.data["angle_words"].copy()
    assert_constraints(w,f,pt)
    t=GapTracker(p,e,w[n:],10)
    h=t.h; ev,vec=t.stats[-2:]
    u=p.vectors(w[:n],e,10)
    e1,r,evr=measure(u,h,vec,ev)
    initial=e1
    s0=static_t(w)
    for it in range(q.steps):
        mass,(g,)=angle_pullback(e,w[:n],10,u,4*evr[:,None]*(u@r))
        curv=2*evr[:,None]**2*mass
        new=None
        for curvature in (1.,.5,.1):
            order,c,m=propose(w[:n],g,curv,locked,curvature)
            for k in sorted({min(x,len(order)) for x in (76,48,32,16,8,4,2,1)},reverse=True):
                if not k:break
                ww=w[:n].copy(); rr=order[:k]
                ww[rr,c[:k]]=(ww[rr,c[:k]]+m[:k])%1024
                uu=p.vectors(ww,e,10)
                e2,r2,ev2=measure(uu,h,vec,ev)
                if e2<e1-1e-12:
                    new=ww,uu,e2,r2,ev2
                    break
            if new:break
        if new is None:break
        w[:n],u,e1,r,evr=new
    assert_constraints(w,f,pt)
    exact=evaluate_words(p.inputs,w,e,10)
    if abs(exact["error_1"]-e1)>1e-9 or not passes_accuracy(exact): raise ArithmeticError(exact)
    tforward=static_t(w)
    v=exact["lambda_eff"]*(8480+2*sum(tforward))*681
    data=p.data|dict(angle_words=w)
    with q.out.open("xb") as h:
        np.savez_compressed(h,**data)
    say(phase="best",metrics=exact,full=f,retained_partial=pt,archive=q.out.name,
        sha256=digest(q.out),angular_t=tforward,forward_t=sum(tforward),static_score=v,
        before_error_1=initial,before_forward_t=sum(s0),verified_circuit=False)
if __name__=="__main__":main()
