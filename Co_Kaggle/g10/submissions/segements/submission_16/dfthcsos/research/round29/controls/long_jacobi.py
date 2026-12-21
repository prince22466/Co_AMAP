"""Recheck the fixed-input channel rotation comparison with 12 Jacobi sweeps."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from dfthcsos.verify import load_inputs, evaluate_words
from lcu_rotate import rotate

def run(a):
    d=dict(np.load(a.archive,allow_pickle=False));W=d["W"]
    initial=np.concatenate((W,d["H2_I"][:,None,:]),axis=1)
    t0=time.perf_counter()
    w,off,trace=rotate(W,d["H2_I"]-W.sum(axis=1),a.sweeps,7625)
    elapsed=time.perf_counter()-t0
    H2=off+w.sum(axis=1)
    final=np.concatenate((w,H2[:,None,:]),axis=1)
    drift=np.max(np.abs(initial@initial.transpose(0,2,1)-final@final.transpose(0,2,1)))
    assert drift<1.e-10
    p=d|dict(W=w,w=w,H2_I=H2)
    result=evaluate_words(load_inputs(p),d["angle_words"],d["tree_edges"],int(d["bits"]))
    lookup=json.loads(a.lookup.read_text())
    sha=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    assert lookup["archive_sha256"]==sha and lookup["checks"]>0
    h=lookup["metrics"]; q=lookup["exact_resource_api"]
    for k in ("error_1","error_2","E_gap"):
        np.testing.assert_allclose(h[k],result[k],atol=2.e-9,rtol=0.)
    price=result["lambda_eff"]*q["toffoli"]*q["qubits"]
    doc=dict(archive_sha256=sha,exact_word_metrics=result,sweeps=trace,
             wall_rotate_s=elapsed,maximum_augmented_gram_drift=drift,
             pre_rejection_cost=price,held_lookup_TQ=q["toffoli"]*q["qubits"],
             scope="Longer fixed-input reference, not an official score or equal-wall benchmark")
    a.out.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    print(price,elapsed,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("lookup",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--sweeps",type=int,default=12)
    run(p.parse_args())
