"""Measure whether bigger FeMoCo channel blocks buy chemistry within +3× budget."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import heuristic_costs
from quantized_pursuit import read_target, quantize
from teacher_union import global_projection_floor, costs, word_e2
from shared_chart import fitted_cont, refit

SHA="2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d"
BUDGET=3355599588.3155375/(1.851791184745198+3.)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=18);p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.seed.read_bytes()).hexdigest()==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c0=w.shape
    out={}
    for c in (28,34,40,44):
        ext=np.zeros((r,b,c));ext[:,:,:c0]=w
        assert np.array_equal(ext[:,:,:c0],w)
        start,matched=refit(t,pair,u,ext,a.sweeps)
        est=heuristic_costs(n,r,b,c,bits); ts=est["toffoli"]+2*8857
        q=est["qubits"]+35
        rate=BUDGET/(ts*q)
        print("frozen",c,matched[-1],"ref score at old lambda",ts*q*65.08994484571545,
              "allowed lambda",rate,flush=True)
        rec=dict(frozen_E2_exact_trace_Ha=matched,shape=[r,b,c],lambda_cap_at_held_lookup=rate,
            held_lookup_reference_cost=ts*q*65.08994484571545)
        if c in (28,34,40):
            cu,cw,trace=fitted_cont(t,pair,u,start,a.steps)
            ww,uq=quantize(cu.reshape(-1,n),edges,bits);uq=uq.reshape(u.shape)
            wc,ff=refit(t,pair,uq,cw,a.sweeps)
            aw=np.concatenate((d["actual"][:n],ww))
            e2=word_e2(wc,uq,aw,edges,bits)
            assert abs(e2-ff[-1])<2.e-8
            px=costs(aw,wc.shape,bits)[0]
            lo=global_projection_floor(t,pair.feature(uq))
            arch=a.out/f"C{c}.npz"
            np.savez_compressed(arch,u=uq,w=wc,tree_edges=edges,bits=bits,actual=aw,
                                words=ww.reshape(r,b,-1))
            rec.update(E2_exact_Ha=e2,continuous_trace_Ha=trace,E2_exact_trace_Ha=ff,
                global_projection_floor_Ha=lo,resources=[px],archive_sha256=hashlib.sha256(arch.read_bytes()).hexdigest())
            print("mobilized",c,e2,lo,trace[-1],px,flush=True)
        out[f"C{c}"]=rec
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SHA,
        s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=out),indent=2)+"\n")

if __name__=="__main__":
    main()
