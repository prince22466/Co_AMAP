"""One-thread matched timings on held FeMoCo group states, not circuit performance."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from coupled_retract import x_from,gram,pairing
from quantized_pursuit import read_target
from fast_profile import profile
from profiled_angles import profile as oracle


def bench(s14, seed):
    t,pair,_=read_target(s14)
    d=dict(np.load(seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"]);h=np.pi/(1<<(bits-1))
    x=x_from(u,w,pair);res=t-gram(x)
    order=[g for s in pairing(x,res) for g in s]
    g=order[0]
    a=tab[pair.n:].reshape(*w.shape[:2],-1)[g]*h
    r=res+x[g].T@x[g]
    std=[];fast=[];v=[]
    # Interleave to avoid granting one arm exclusive early warmup.
    for i in range(10):
        delta=((np.arange(a.size).reshape(a.shape)%5)+i-4.)*2.e-4
        s={};out={}
        for name,f in [("svd",oracle),("chol",profile)][::1 if i%2 else -1]:
            a0=perf_counter();out[name]=f(a+delta,r,pair,e,w.shape[-1],0.,None,h)
            s[name]=perf_counter()-a0
        std.append(s["svd"]);fast.append(s["chol"])
        v.append((abs(out["svd"][0]-out["chol"][0]),
                 float(np.abs(out["svd"][1]-out["chol"][1]).max())))
    err=np.asarray(v).max(axis=0)
    assert np.max(err)<2.e-8
    return dict(seed_sha256=sha256(seed.read_bytes()).hexdigest(),held_group=int(g),
                measured_eval_count=len(v),svd_median_seconds=median(std),chol_median_seconds=median(fast),
                local_profile_runtime_ratio=median(std)/median(fast),
                maximum_objective_abs_delta=err[0],maximum_gradient_abs_delta=err[1])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    a=p.parse_args()
    print(json.dumps(bench(a.s14,a.seed),indent=2))
