"""Warm transfer a passed FeMoCo one-body frame to a changed two-body chart."""
import argparse
import hashlib
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.linalg import qr
from polish_e1 import Physical, decode
from dfthcsos.verify import evaluate_words

OLD="e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87"
CAP=3355599588.3155375/(1.851791184745198+3.)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path);p.add_argument("normalized",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--rounds",type=int,default=10);p.add_argument("--iterations",type=int,default=32)
    p.add_argument("--TQ",type=int,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
    assert sha(a.old)==OLD
    ph=Physical(a.normalized);d=np.load(a.old,allow_pickle=False);n=ph.n
    assert np.array_equal(ph.edges,d["tree_edges"]) and int(d["bits"])==ph.bits
    old_w=np.asarray(d["W"],dtype=float)
    old_a=(d["H2_I"]-old_w.sum(axis=1)).ravel()
    oo=decode(d["angle_words"],ph.edges,ph.bits)
    phi=ph.pair.feature(oo[n:].reshape(*old_w.shape[:2],n))
    oldx=(old_w.transpose(0,2,1)@phi).reshape(-1,len(ph.base))
    exact_old_h=ph.base-old_a@oldx
    word=ph.seed_words.copy();word[:n]=d["angle_words"][:n]
    q=qr(ph.pair.feature(oo[:n]).T,mode="economic",check_finite=False)[0]
    actual=ph.base-ph.seed_a@ph.x
    cap=CAP/a.TQ
    z=ph.x
    E=actual-exact_old_h
    Q=z@q
    gram=z@z.T
    projected=gram-Q@Q.T
    h=actual-q@(q.T@actual)
    ridge=np.eye(len(gram))
    screened=[]
    v=ph.seed_a.copy(); start=ph.stats(v,word)
    for mode,G,B in (("transport-matrix",gram,z@E),("transport-subspace",projected,z@h)):
        for price in (.003,.02,.1,.38):
            delta=np.linalg.solve(G+price*ridge,B)
            for lam in (1.,.75,.50,.25):
                trial=ph.seed_a+lam*delta
                m=ph.stats(trial,word)
                if m["Lambda"]>49. and m["gap_Ha"]>3.914898 and m["lambda_eff"]<=cap:
                    screened.append((dict(init=mode,penalty=price,amount=lam,**m),trial))
    base_good=start["gap_Ha"]>3.914898 and start["lambda_eff"]<=cap and start["Lambda"]>49
    if base_good:screened.append((dict(init="carry-words-only",**start),v))
    starts=[("cold",ph.seed_a.copy(),ph.seed_words.copy())]
    if screened:
        conf,v=min(screened,key=lambda z:z[0]["E1_Ha"])
        starts.append(("transport",v,word.copy()))
    else:
        conf=None
    receipt=dict(src=OLD,dst=sha(a.normalized),cap=cap,buffered_TQ=a.TQ,
        initial_cold=ph.stats(ph.seed_a,ph.seed_words),initial_carry=start,
        chosen_transport=conf,candidates=[m for m,_ in screened],arms={})
    low={}
    for tag,offset,words in starts:
        trace=[ph.stats(offset,words)]
        for t in range(a.rounds):
            words,one=ph.sweep(offset,words,t,True)
            offset,details=ph.offset_fit(offset,words,cap,a.iterations)
            m=dict(step=t+1,**ph.stats(offset,words))
            trace.append(m)
            print(tag,m,flush=True)
        dst=a.out/(tag+".npz")
        pp=ph.word_shift(offset,words)
        np.savez_compressed(dst,**pp)
        # Reuse the already validated official data instead of rereading it.
        pnew=replace(ph.p,W=offset.reshape(ph.p.W.shape),params=pp)
        m=evaluate_words(pnew,words,ph.edges,ph.bits)
        assert abs(m["error_1"]-trace[-1]["E1_Ha"])<1.e-9
        assert abs(m["lambda_eff"]-trace[-1]["lambda_eff"])<1.e-8
        receipt["arms"][tag]=dict(metrics=m,trace=trace,archive_sha256=sha(dst))
        low[tag]=m["error_1"]
        (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print("final",low,flush=True)

if __name__=="__main__":
    main()
