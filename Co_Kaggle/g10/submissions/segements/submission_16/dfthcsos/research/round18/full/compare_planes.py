"""Compare partial upgrades and disjoint extensions on the fixed FeMoCo instance."""
import argparse
import json
from pathlib import Path
import numpy as np
from angle_screen import Problem
from compact_refine import State
from dfthcsos.verify import evaluate_words, passes_accuracy
from ninth_plane import assert_constraints, digest, move_choice, one_gradient, say, static_t, targets

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("source", type=Path)
    a.add_argument("receipt", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--trials", type=int, default=48)
    a.add_argument("--e2-cap", type=float, default=.020)
    a.add_argument("--mode", choices=("upgrade", "disjoint"), required=True)
    q = a.parse_args()
    raw = q.receipt.read_text()
    try:
        prior = json.loads(raw)
    except json.JSONDecodeError:
        prior = json.loads(raw.splitlines()[-1])
    if prior["sha256"] != digest(q.source):
        raise ValueError("Pinned molecular checkpoint SHA mismatch")
    f = prior["full"]
    pt = prior["retained_partial"]
    if len({v for lock in f+pt for v in lock[:2]}) != 2*(len(f)+len(pt)):
        raise ValueError("Require disjoint prior angle-column locks")
    p = Problem(q.source)
    n = p.n
    e = p.data["tree_edges"]
    w = p.data["angle_words"]
    st = State(p,e,w[n:].copy(),10)
    assert_constraints(w,f,pt)
    source = evaluate_words(p.inputs,w,e,10)
    src_t = sum(static_t(w))
    old = source["lambda_eff"]*(8480+2*src_t)*681
    say(phase="source",source_sha256=prior["sha256"],metrics=source,
        forward_t=src_t,static_score=old)
    g,k = st.grad()
    g1,k1 = one_gradient(p,w[:n],e,st.x)
    options = []
    blocked={v for lock in f+pt for v in lock[:2]}
    pairs=pt if q.mode=="upgrade" else [[i,i+5] for i in range(w.shape[1]-5)
                                         if i not in blocked and i+5 not in blocked]
    say(phase="pool",mode=q.mode,pairs=pairs,ceiling=q.trials)
    for i,j in pairs:
        one = move_choice(w[:n],g1,k1,i,j)
        two = move_choice(w[n:],g,k,i,j)
        used = set()
        for scale in (.03,.3,1.,0.):
            h,changed,risk = targets(i,j,w,(one[0],two[0]),scale)
            if h.tobytes() in used:
                continue
            used.add(h.tobytes())
            options.append((risk,i,j,scale,h,changed,one,two))
    best = (old,None)
    for k,(_,i,j,scale,h,changed,one,two) in enumerate(
            sorted(options,key=lambda o:o[:4])[:q.trials],1):
        r = changed[changed>=n]-n
        o = changed[changed<n]
        delta,_ = st.trial(r,two[1][r],two[2][r])
        e2 = float(np.sqrt(st.cost2+delta))
        rec = dict(phase="trial",trial=k,pair=[i,j],moved=len(changed),e2=e2,first_weight=scale)
        if e2 > q.e2_cap:
            say(**rec)
            continue
        ww = w.copy()
        ww[o,one[1][o]] = (ww[o,one[1][o]]+one[2][o])%1024
        ww[r+n,two[1][r]] = (ww[r+n,two[1][r]]+two[2][r])%1024
        lock = f+[[i,j,np.flatnonzero(h).tolist()]]
        remaining = [[u,v] for u,v in pt if (u,v)!=(i,j)]
        assert_constraints(ww,lock,remaining)
        if q.mode=="upgrade":
            assert_constraints(ww,[],[[i,j]])  # full implies original partial
        m = evaluate_words(p.inputs,ww,e,10)
        if abs(m["error_2"]-e2)>1e-10:
            raise ArithmeticError("E2")
        if not passes_accuracy(m):
            say(**rec,metrics=m,pass_word=False)
            continue
        t = static_t(ww)
        score = m["lambda_eff"]*(8480+2*sum(t))*681
        say(**rec,metrics=m,pass_word=True,forward_t=sum(t),static_score=score)
        if score < best[0]:
            best = (score,(ww,lock,remaining,m,t))
    if best[1] is None:
        say(phase="reject",reason="No improving word candidate",available=len(options))
        return
    ww,lock,remaining,m,t = best[1]
    data = p.data|dict(U=p.vectors(ww[n:],e,10).reshape(p.w.shape[:2]+(n,)),angle_words=ww)
    with q.out.open("xb") as h:
        np.savez_compressed(h,**data)
    say(phase="best",archive=q.out.name,sha256=digest(q.out),full=lock,
        retained_partial=remaining,metrics=m,angular_t=t,forward_t=sum(t),mode=q.mode,available=len(options),
        static_score=best[0],verified_circuit=False)
if __name__ == "__main__":
    main()
