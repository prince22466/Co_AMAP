"""Repair fixed FeMoCo chemistry only after installing a provisional lookup lock."""
import argparse
import json
from pathlib import Path
import numpy as np
from angle_screen import Problem
from dfthcsos.verify import evaluate_words, passes_accuracy
from gap_aware_lattice import GapTracker
from ninth_plane import assert_constraints, digest, say, static_t
from repair_eighteenth import error_one, propose
from prelock import SHA

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("seed",type=Path);a.add_argument("receipt",type=Path)
    a.add_argument("out",type=Path);a.add_argument("--steps",type=int,default=32)
    arg=a.parse_args()
    prior=json.loads(arg.receipt.read_text().splitlines()[-1])
    if not (prior["phase"]=="prelocked" and prior["sha256"]==digest(arg.seed)
            and prior["source_sha256"]==SHA):
        raise ValueError("Wrong pinned provisional checkpoint")
    f=prior["full"]; pt=prior["retained_partial"]; added=prior["pair"]
    assert f[-1][:2]==added
    ref=(1814709651.6649196,22723)
    p=Problem(arg.seed); n=p.n; edges=p.data["tree_edges"]
    w=p.data["angle_words"].copy(); assert_constraints(w,f,pt)
    locked=sorted({v for row in f+pt for v in row[:2]})
    tracker=GapTracker(p,edges,w[n:],10); st=tracker.st
    one=p.vectors(w[:n],edges,10)
    m0=evaluate_words(p.inputs,w,edges,10)
    if abs(m0["error_2"]-np.sqrt(st.cost2))>1.e-10:
        raise ArithmeticError("Seed word/state disagreement")
    best=(np.inf,None)
    checks=0
    for it in range(arg.steps+1):
        err=float(np.sqrt(st.cost2))
        if it==0 or it%4==0 or it==arg.steps or (err<.020 and checks<3):
            w[n:]=st.words
            assert_constraints(w,f,pt)
            m=evaluate_words(p.inputs,w,edges,10)
            if abs(m["error_2"]-err)>1.e-10:
                raise ArithmeticError("Incremental E2 mismatch")
            t=static_t(w)
            score=m["lambda_eff"]*(8480+2*sum(t))*681
            ok=bool(passes_accuracy(m) and sum(t)<ref[1] and score<ref[0])
            say(phase="checkpoint",step=it,pair=added,metrics=m,forward_t=sum(t),
                static_score=score,pass_word=bool(passes_accuracy(m)),improves=ok)
            if ok:
                checks+=1
                if score<best[0]:
                    best=(score,(w.copy(),m,t,it))
                if checks>=3 and m["error_2"]<=.01998:
                    break
        if it==arg.steps:
            break
        g,k=st.grad(); selected=None
        for curvature in (1.,.5):
            rr,cc,change=propose(st,g,k,locked,curvature)
            for batch in sorted({min(x,len(rr)) for x in (160,96,48,24,12,6,3,1)}- {0},reverse=True):
                z=tracker.trial(rr[:batch],cc[:batch],change[:batch])
                delta,_,h,stats=z; raw,gap,eff=stats[:3]
                if (delta < -1e-14 and raw>49 and gap>3.914898 and np.isfinite(eff)
                        and error_one(one,h,stats)<=.0199):
                    selected=(z,batch)
                    break
            if selected:
                break
        if not selected:
            say(phase="stalled",step=it,error_2_ha=err)
            break
        tracker.apply(selected[0])
        say(phase="repair_step",step=it+1,rows=selected[1],
            error_2_ha=float(np.sqrt(st.cost2)))
    if best[1] is None:
        say(phase="reject",reason="No improving verified word checkpoint")
        return
    words,m,t,it=best[1]
    assert_constraints(words,f,pt)
    data=p.data|dict(U=p.vectors(words[n:],edges,10).reshape(p.w.shape[:2]+(n,)),angle_words=words)
    with arg.out.open("xb") as file:
        np.savez_compressed(file,**data)
    say(phase="best",archive=arg.out.name,sha256=digest(arg.out),pair=added,step=it,
        full=f,retained_partial=pt,metrics=m,angular_t=t,forward_t=sum(t),
        static_score=best[0],verified_circuit=False)
if __name__=="__main__":
    main()
