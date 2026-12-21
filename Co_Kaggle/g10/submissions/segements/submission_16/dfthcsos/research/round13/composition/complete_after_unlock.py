"""Recomplete inactive high branches after an actual sixth-bit chemistry fit."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs,evaluate_words
from dead_branch_completion import dead_mask,optimize
from minimum_mixed_basis import estimate,emit

def go(path,out,sweeps,checks):
    out.mkdir()
    with np.load(path,allow_pickle=False) as dat:d=dict(dat)
    t=d["actual"]; e=d["tree_edges"]; u,w=d["u"],d["w"]
    assert int(d["bits"])==6 and np.any(t&1)
    n=u.shape[-1]
    src=reconstruct_u_vectors(t/32,e)
    # Derive reachability on true b6 words, not the coarsened prefix.
    dead=dead_mask(t,e,6)
    packed_hi=t>>1
    m=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(n*(n+1)//2)))
    e2=evaluate_words(m,t,e,6)["error_2"]
    record=dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope="Actual b6 fitted chemistry words kept identical in physical decode; no full score",
                C=w.shape[2],E2_ha=e2,active_lowbit_ones=int(np.count_nonzero(t&1)),
                cases={})
    winner=None
    for j in (7,8):
        new,trace=optimize(packed_hi,dead,5,j,sweeps,checks)
        nt=2*new+(t&1)
        np.testing.assert_equal(nt&15,t&15)
        assert np.all((nt==t)|dead)
        np.testing.assert_allclose(reconstruct_u_vectors(nt/32,e),src,atol=2e-14)
        err=evaluate_words(m,nt,e,6)["error_2"]
        np.testing.assert_allclose(err,e2,atol=2e-13)
        old=estimate(t,6,6,0,w.shape,j,"quotient")
        final=estimate(nt,6,6,0,w.shape,j,"quotient")
        if final["angle_width"]>128: continue
        record["cases"][str(j)]=dict(before=old,after=final,trace=trace,changed=int(np.count_nonzero(nt!=t)))
        if winner is None or final["proxy_lambda52"]<winner[0]["proxy_lambda52"]:
            winner=final,nt,j
    final,nt,j=winner
    emit(nt,6,final,out/"exact",True)
    record.update(best_J=j,lookup_semantics="PASS")
    (out/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record),flush=True)

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
p.add_argument("--sweeps",type=int,default=5);p.add_argument("--checks",type=int,default=16)
a=p.parse_args();go(a.archive,a.out,a.sweeps,a.checks)
