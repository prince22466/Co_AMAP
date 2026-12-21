"""Price and refit B69 channels at identical physical ANGLE words and tree."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import heuristic_costs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from channel_frontier import refit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path); p.add_argument("seed",type=Path)
    p.add_argument("price",type=Path); p.add_argument("out",type=Path)
    p.add_argument("--caps",nargs="+",type=int,default=[18,20,24,28])
    p.add_argument("--sweeps",type=int,default=5)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    d=np.load(a.seed,allow_pickle=False)
    H,pair,_=read_target(a.s14)
    r,b,c=d["w"].shape
    words=d["actual"]
    n=len(d["u"][0,0])
    bits=int(d["bits"])
    u=reconstruct_u_vectors(words[n:]/(1<<(bits-1)),d["tree_edges"]).reshape(r,b,n)
    np.testing.assert_allclose(u,d["u"],rtol=0.,atol=5.e-14)
    F=pair.feature(u).reshape(r,b,-1)
    price=json.loads(a.price.read_text())
    assert price["archive_sha256"]==sha(a.seed)
    control=min(price["plans"],key=lambda z:z["cost_TQ"])
    T=float(control["angles_T_pass"]);phase=control["J"]*bits
    width=(len(words)-1).bit_length()
    temp=control["angle_Q"]-phase-width
    if isinstance(T,float) and T.is_integer(): T=int(T)
    cap=3355599588.3155375/(1.851791184745198+3.)
    traces,weights=refit(H,F,d["w"],a.caps,a.sweeps,return_weights=True)
    by={}
    for k,W in weights.items():
        h=heuristic_costs(76,r,b,k,bits)
        Q=h["persistent_qubits"]+phase+max(temp,h["temporary_qubits"])
        total=2*T+h["toffoli"]
        if k==c:
            assert Q==control["scored_Q"] and total*Q==control["cost_TQ"]
        path=a.out/f"c{k}.npz"
        np.savez_compressed(path,u=u,w=W,bits=bits,tree_edges=d["tree_edges"],
                            words=d["words"],actual=words)
        E2=traces[k]["E2_trace_Ha"][-1]
        z=(W.transpose(0,2,1)@F).reshape(r*k,-1)
        np.testing.assert_allclose(np.linalg.norm(H-z.T@z),E2,atol=2.e-9,rtol=0.)
        by[f"c{k}"]=dict(E2_Ha=E2,shape=list(W.shape),output_sha256=sha(path),
                trace=traces[k]["E2_trace_Ha"],T_pass=T,total_T=total,total_Q=Q,
                TQ=total*Q,lambda_cap=cap/(total*Q))
    receipt=dict(seed_sha256=sha(a.seed),s14_sha256=sha(a.s14),price_sha256=sha(a.price),
        arms=by,coefficient_sweeps=a.sweeps,
        scope="Fixed actual words, matched coefficient refit. Exact static ANGLE bill only; standalone chemistry and lambda remain unverified.")
    (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt,flush=True)

if __name__=="__main__":
    main()
