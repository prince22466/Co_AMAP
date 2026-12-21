"""Bounded fixed-FeMoCo one-body transport screen at a measured layout cap."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import qr,eigh
from dfthcsos.verify import evaluate_words
from polish_e1 import Physical,decode,CAP

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path);p.add_argument("chart",type=Path)
    p.add_argument("price",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=3)
    p.add_argument("--buffer-TQ",type=int,default=24000)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    doc=json.loads(a.price.read_text())
    assert doc["archive_sha256"]==sha(a.chart)
    cap=CAP/(doc["plans"][0]["cost_TQ"]+a.buffer_TQ)
    ph=Physical(a.chart)
    old=dict(np.load(a.old,allow_pickle=False)); n=ph.n
    assert old["bits"]==ph.bits and np.array_equal(old["tree_edges"],ph.edges)
    wf=old["W"]
    prev=decode(old["angle_words"],ph.edges,ph.bits)
    xa=(wf.transpose(0,2,1)@ph.pair.feature(prev[n:].reshape(*wf.shape[:2],n))).reshape(-1,len(ph.base))
    oa=(old["H2_I"]-wf.sum(axis=1)).ravel()
    target=ph.base-oa@xa

    words=ph.seed_words.copy();words[:n]=old["angle_words"][:n]
    q=qr(ph.pair.feature(prev[:n]).T,mode="economic",check_finite=False)[0]
    X=ph.x; G=X@X.T; H=X@q
    h=ph.base-ph.seed_a@X
    trials=[]
    for mode,M,b in (("transfer-full",G,X@(h-target)),
                     ("transfer-orthogonal",G-H@H.T,X@(h-q@(q.T@h)))):
        e,u=eigh((M+M.T)*.5,check_finite=False)
        z=u.T@b
        for pad in (.0004,.002,.01,.05,.22,.85):
            v=u@(z/(np.maximum(0.,e)+pad))
            for scale in (.2,.4,.6,.8,1.):
                x=ph.seed_a+scale*v
                m=ph.stats(x,words)
                trials.append((dict(init=mode,regularizer=pad,amount=scale,**m),x))
    trials.append((dict(init="carry-words",**ph.stats(ph.seed_a,words)),ph.seed_a))
    def legal(m):
        return m["lambda_eff"]<=cap and m["gap_Ha"]>3.914898 and m["Lambda"]>49.
    safe=[(m,x) for m,x in trials if legal(m)]
    starts=[("cold",ph.seed_a.copy(),ph.seed_words.copy())]
    if safe:
        selected,omega=min(safe,key=lambda z:z[0]["E1_Ha"])
        starts.append(("warm",omega,words))
    else:selected=None
    doc=dict(old_sha256=sha(a.old),chart_sha256=sha(a.chart),resource_plan_sha256=sha(a.price),
            lambda_ceiling=cap,buffer_TQ=a.buffer_TQ,best_initial_warm=selected,
            trials=[m for m,x in trials],
            scope="Bounded warm transport and alternating screen; failure is not an impossibility bound.",
            arms={})
    f=a.out/"receipt.json"
    for tag,v,w in starts:
        trace=[ph.stats(v,w)]
        for k in range(a.steps):
            w,sw=ph.sweep(v,w,k,True)
            v,detail=ph.offset_fit(v,w,cap,32)
            m=ph.stats(v,w)
            trace.append(dict(step=k+1,word_sweep=sw,**m))
            print(tag,trace[-1],flush=True)
            if legal(m) and m["E1_Ha"]<=.0198:break
        pp=ph.word_shift(v,w)
        p0=replace(ph.p,W=v.reshape(ph.p.W.shape),params=pp)
        m=evaluate_words(p0,w,ph.edges,ph.bits)
        assert abs(m["error_1"]-trace[-1]["E1_Ha"])<1.e-9
        assert abs(m["lambda_eff"]-trace[-1]["lambda_eff"])<1.e-8
        path=a.out/f"{tag}.npz"
        np.savez_compressed(path,**pp)
        doc["arms"][tag]=dict(metrics=m,trace=trace,archive_sha256=sha(path))
        f.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
        print(tag,m,flush=True)

if __name__=="__main__":
    main()
