"""Dirty-incoming exact XOR and full address test for FeMoCo ANGLE windows."""
import argparse
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import register_layout
from compact_qrom import bit_table
from compact_lookup_frontier import case
from shannon_lookup import build,setup,windows,counts


def check(delta,bits,k,l,seed=42):
    n, v, _=setup(delta,bits)
    c=build(delta,bits,k,l)
    q,t=counts(n,v.shape[1],k,l,windows(v,n,k))
    assert q==c.num_qubits and t==c.operation_statistics().num_toffoli_like
    s=km.Simulator(4*(1<<n),seed=seed,debug_print=False)
    s.use_same_registers_as(c)
    layout=register_layout([c]); sel=layout.selection
    wrd=km.array([q for word in layout.words for q in word])
    addr=np.tile(np.arange(1<<n),4)
    az=((addr[None]>>np.arange(n)[:,None])&1).astype(bool)
    rng=np.random.default_rng(seed)
    z=rng.integers(0,2,(bits*delta.shape[1],len(addr))).astype(bool)
    w=z.copy(); real=addr<len(delta)
    w[:,real]^=bit_table(delta,bits)[addr[real]].T
    work=list(km.q(i) for i in range(c.num_qubits) if i not in layout.public_qubits)
    s.write_across_shots(sel,az); s.write_across_shots(wrd,z)
    for expected in [w,z]:
        s.do(c)
        np.testing.assert_array_equal(s.read_across_shots(wrd),expected)
        np.testing.assert_array_equal(s.read_across_shots(sel),az)
        assert not np.any(s.read_phase_flipped_across_shots())
        assert not work or not np.any(s.read_across_shots(work))
    print("PASS",len(delta),bits,delta.shape[1],k,l,t,q,4*(1<<n),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",type=Path)
    p.add_argument("--batch",type=int,default=7)
    p.add_argument("--prefix",type=int,default=2)
    p.add_argument("--lo",type=int,default=6)
    a=p.parse_args()
    if a.case:
        _,bits,_,words,_,_=case(a.case)
        for batch in batch_deltas(words,a.batch):
            check(batch,bits,a.prefix,a.lo)
    else:
        rng=np.random.default_rng(998)
        for n,bits,j,l,k,rows in ((3,4,3,2,1,7),(4,5,4,2,2,15),(4,5,4,3,1,13),(6,5,5,4,1,47),(6,5,5,4,2,35)):
            d=rng.integers(0,1<<bits,(rows,j),dtype=np.int64)
            d[1::4,:]=0
            d[:,-1]=d[:,0]
            check(d,bits,k,l)
