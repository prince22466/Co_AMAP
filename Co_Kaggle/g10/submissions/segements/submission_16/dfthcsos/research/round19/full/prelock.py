"""Install a provisional exact lookup lock on the fixed R18 FeMoCo archive."""
import argparse
import json
from pathlib import Path
import numpy as np
from angle_screen import Problem
from compact_refine import State
from dfthcsos.verify import evaluate_words, passes_accuracy
from ninth_plane import assert_constraints, digest, move_choice, one_gradient, say, static_t, targets

SHA="b646f367aac73b0650b538fe50c9f66a7e31b85697921f17f632b00e96536f4b"

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("source",type=Path);a.add_argument("receipt",type=Path)
    a.add_argument("out",type=Path);a.add_argument("--left",type=int,required=True)
    arg=a.parse_args()
    prior=json.loads(arg.receipt.read_text())
    if not (digest(arg.source)==prior["sha256"]==SHA):
        raise ValueError("Wrong pinned Round 18 FeMoCo archive")
    p=Problem(arg.source); n=p.n; edges=p.data["tree_edges"]; w=p.data["angle_words"]
    f=prior["full"]; pt=prior["retained_partial"]; i=arg.left; j=i+5
    blocked={v for lock in f+pt for v in lock[:2]}
    if not (0<=i<j<w.shape[1]) or i in blocked or j in blocked:
        raise ValueError("This experiment requires a new disjoint pair")
    assert_constraints(w,f,pt)
    source=evaluate_words(p.inputs,w,edges,10)
    st=State(p,edges,w[n:],10)
    g,k=st.grad(); g1,k1=one_gradient(p,w[:n],edges,st.x)
    one=move_choice(w[:n],g1,k1,i,j); two=move_choice(w[n:],g,k,i,j)
    seen=set(); variants=[]
    t0=sum(static_t(w)); source_score=source["lambda_eff"]*(8480+2*t0)*681
    say(phase="source",pair=[i,j],metrics=source,forward_t=t0,static_score=source_score)
    for scale in (.03,.3,1.,0.):
        h,changed,risk=targets(i,j,w,(one[0],two[0]),scale)
        if h.tobytes() in seen:
            continue
        seen.add(h.tobytes())
        o=changed[changed<n]; r=changed[changed>=n]-n
        x=w.copy()
        x[o,one[1][o]]=(x[o,one[1][o]]+one[2][o])%1024
        x[n+r,two[1][r]]=(x[n+r,two[1][r]]+two[2][r])%1024
        lock=f+[[i,j,np.flatnonzero(h).tolist()]]
        assert_constraints(x,lock,pt)
        m=evaluate_words(p.inputs,x,edges,10)
        t=sum(static_t(x))
        score=m["lambda_eff"]*(8480+2*t)*681
        direct=bool(passes_accuracy(m) and score<source_score)
        say(phase="trial",pair=[i,j],first_weight=scale,risk=risk,metrics=m,
            changed_rows=len(changed),forward_t=t,static_score=score,
            direct_word_pass=bool(passes_accuracy(m)),direct_improvement=direct)
        # Allow near misses as *internal* repair seeds, never as results.
        if (m["error_2"]<=.0225 and m["error_1"]<=.0199 and m["Lambda"]>49
                and m["E_gap"]>3.914898 and m["gap_in_domain"] and t<t0):
            variants.append((m["error_2"],score,scale,x,lock,m,t,direct))
    if not variants:
        say(phase="reject",reason="No provisional candidate in the bounded window")
        return
    _,score,scale,x,locks,m,t,direct=min(variants,key=lambda v:v[:3])
    data=p.data|dict(U=p.vectors(x[n:],edges,10).reshape(p.w.shape[:2]+(n,)),angle_words=x)
    with arg.out.open("xb") as file:
        np.savez_compressed(file,**data)
    say(phase="prelocked",archive=arg.out.name,sha256=digest(arg.out),pair=[i,j],
        source_sha256=SHA,metrics=m,forward_t=t,static_score=score,
        direct_improvement=direct,full=locks,retained_partial=pt,
        pass_word=bool(passes_accuracy(m)),verified_circuit=False)
if __name__=="__main__":
    main()
