"""30x FeMoCo resource budgets and existing Gray-prefix exact-table count.

Static compiler counts are not all-compiler lower bounds or verifier results.
One ANGLE forward pass is half of its official scored Toffoli count.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


def configure(g10):
    global SpinFreeData_V1, batch_deltas
    sys.path.insert(0, str(g10 / "competition_material/google-verifiable-quantum-circuit-compilation"))
    from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
    from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas

S14=3355599588.3155375
TARGET=S14/30
LAM=46.78617959252637
N=76
def resource(shape,bits):
    mod=SpinFreeData_V1(*shape,N,10,bits)
    o,i=mod.outer_state_prep_qubit_cost(),mod.inner_state_prep_qubit_cost()
    return (mod.outer_state_prep()+mod.inner_state_prep()+mod.givens_rotations(),
            o['persistent']+i['persistent'],max(o['temporary'],i['temporary']))
def budget(shape,bits,batch,width,lam):
    a=(N+shape[0]*shape[1]-1).bit_length()
    if not a+batch*bits<=width<=128: raise ValueError('ANGLE width')
    t,p,s=resource(shape,bits)
    q=p+batch*bits+max(s,width-a-batch*bits)
    return t,q,math.floor((TARGET/(lam*q)-t)/2)
def split_counts(words,bits,batch):
    n=(len(words)-1).bit_length()
    v=np.zeros((1<<n,batch),dtype=np.int64)
    totals=np.zeros(n,dtype=np.int64)
    for d in batch_deltas(words,batch):
        v[:len(d)]=d
        change=np.any(v[1:]!=v[:-1],axis=1)
        prefix=np.r_[0,np.cumsum(change,dtype=np.int64)]
        for ell in range(1,n):
            a=1<<ell
            at=np.arange(0,len(v),a)
            q=np.count_nonzero(prefix[at+a-1]-prefix[at])
            totals[:n-ell]+=q
    for k in range(1,n+1):
        m=k-1
        scratch=max(m,n-k if k>1 else n-k-1,0)
        if n+batch*bits+scratch>128: continue
        overhead=0 if k==1 else (1<<k)*(k-2)+k-1
        yield k,scratch,int(totals[m])+math.ceil(words.shape[1]/batch)*overhead
def compare(path,bits,lam):
    with np.load(path,allow_pickle=False) as a:
        if 'W' in a.files:
            shape=a['W'].shape
            words=a['angle_words']
            kind='native'
        else:
            shape=a['w'].shape
            twobody=a['words'].reshape(shape[0]*shape[1],N-1)
            words=np.vstack((np.zeros((N,N-1),dtype=np.int64),twobody))
            kind='zero one-body placeholder; not a complete table'
    n=(len(words)-1).bit_length()
    rows=[]
    for J in range(1,min(75,(128-n)//bits)+1):
        for split,scratch,t in split_counts(words,bits,J):
            width=n+J*bits+scratch
            prep,q,cap=budget(shape,bits,J,width,LAM)
            _,_,cap52=budget(shape,bits,J,width,lam)
            T=prep+2*t
            rows.append(dict(J=J,prefix_split=split,ANGLE_width=width,angle_T_pass=t,
               angle_T_room_lambda_floor=cap,angle_T_room_at_assumed_lambda=cap52,fixed_T=prep,Q=q,
               max_affordable_lambda=TARGET/(T*q),score_proxy_at_lambda_floor=LAM*T*q))
    rows.sort(key=lambda r:r['score_proxy_at_lambda_floor'])
    return dict(path=str(path), kind=kind, shape=shape, bits=bits, assumed_lambda=lam,
                rows=rows[:3], minimum_fixed_resources=hard_floor(shape))

def hard_floor(shape):
    a = (N + shape[0] * shape[1] - 1).bit_length()
    best = None
    for bits in range(1, 64):
        if a + bits > 128:
            continue
        t, q, _ = budget(shape, bits, 1, a + bits, LAM)
        row = dict(bits=bits, T=t, Q=q, min_score=LAM*t*q)
        if best is None or row["min_score"] < best["min_score"]:
            best = row
    if best is None:
        return None
    best["rules_out_30x"] = best["min_score"] > TARGET
    return best


def self_test(g10):
    src = g10 / "submissions/segements/submission_16/dfthcsos"
    sys.path.insert(0, str(src))
    from compact_qrom import build_compact

    gen = np.random.default_rng(42)
    for count, cols, bits in [(9, 7, 4), (32, 12, 4), (47, 19, 7)]:
        words = gen.integers(0, 1 << bits, (count, cols), dtype=np.int64)
        words[2:6] = 0
        for J in [1, 2, 4]:
            for prefix, ancilla, count in split_counts(words, bits, J):
                built = [build_compact(d,bits,prefix) for d in batch_deltas(words,J)]
                actual = sum(str(c).count("INIT_AND ") + str(c).count("CCX ") for c in built)
                assert actual == count, (actual, count)
                assert max(c.num_qubits for c in built) == (len(words)-1).bit_length()+J*bits+ancilla
    assert hard_floor((64,60,28))["rules_out_30x"]
    assert not hard_floor((27,15,12))["rules_out_30x"]
    print("resource_budget self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g10", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--lambda-eff", type=float, default=52.)
    parser.add_argument("--shape", nargs=3, action="append", type=int, default=[], metavar=("R","B","C"))
    parser.add_argument("tables", nargs="*", help="one or more NPZ:bits arguments")
    args = parser.parse_args()
    configure(args.g10)
    if args.self_test:
        self_test(args.g10)
        return
    if not np.isfinite(args.lambda_eff) or args.lambda_eff < LAM:
        parser.error("--lambda-eff must be finite and at least the FeMoCo physical floor")
    if not args.tables and not args.shape:
        parser.error("supply at least one --shape or table")
    for shape in args.shape:
        if min(shape) < 1:
            parser.error("shape values must be positive")
        print(json.dumps(dict(shape=shape, minimum_fixed_resources=hard_floor(shape)), sort_keys=True))
    for option in args.tables:
        f, brot = option.rsplit(":", 1)
        result = compare(Path(f), int(brot), args.lambda_eff)
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

