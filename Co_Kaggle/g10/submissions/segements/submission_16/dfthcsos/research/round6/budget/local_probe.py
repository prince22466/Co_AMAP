"""Check locally rank-rebased DFS on fixtures and exact control word tables."""
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import register_layout
import kickmix as km
from compact_qrom import bit_table
from compact_lookup_frontier import case,score_card,dfs_dims,configure
from prefix_dfs import build_cached_prefix
from local_dfs import build_local_dfs


def selftest():
    rng=np.random.default_rng(42)
    for n,bits,j,l,k,rows in ((3,4,3,2,1,7),(4,5,4,2,0,15),(4,5,4,3,1,13),(6,5,5,4,1,62)):
        d=rng.integers(0,1<<bits,(rows,j),dtype=np.int64)
        d[:,-1]=d[:,0]
        c=build_local_dfs(d,bits,l,k,compress_output=True)
        s=km.Simulator(4*(1<<n),seed=42,debug_print=False)
        s.use_same_registers_as(c)
        layout=register_layout([c]); sel=layout.selection
        wrd=km.array([q for word in layout.words for q in word])
        addr=np.tile(np.arange(1<<n),4)
        az=((addr[None]>>np.arange(n)[:,None])&1).astype(bool)
        z=rng.integers(0,2,(bits*j,len(addr))).astype(bool)
        w=z.copy(); real=addr<rows
        w[:,real]^=bit_table(d,bits)[addr[real]].T
        work=list(km.q(i) for i in range(c.num_qubits) if i not in layout.public_qubits)
        s.write_across_shots(sel,az); s.write_across_shots(wrd,z)
        for expected in [w,z]:
            s.do(c)
            np.testing.assert_array_equal(s.read_across_shots(wrd),expected)
            np.testing.assert_array_equal(s.read_across_shots(sel),az)
            assert not np.any(s.read_phase_flipped_across_shots())
            assert not work or not np.any(s.read_across_shots(work))
    print("PASS: exact dirty-XOR, padding, reverse and phase/workspace tests",flush=True)


def probe(path, configs):
    shape,bits,w,g,err,metrics=case(path)
    n=(len(g)-1).bit_length()
    result=[]
    for j,l,k in configs:
        q,_=dfs_dims(n,bits*j,l,k)
        if q>128: continue
        t0,t1=0,0
        for batch in batch_deltas(g,j):
            a=build_cached_prefix(batch,bits,l,k,compress_output=True)
            b=build_local_dfs(batch,bits,l,k,compress_output=True)
            assert a.num_qubits==b.num_qubits==q
            t0+=a.operation_statistics().num_toffoli_like
            t1+=b.operation_statistics().num_toffoli_like
        assert t1<=t0
        row=dict(archive=path.name,shape=list(shape),E2_ha=metrics["error_2"],bits=bits,
                 compare={"base_forward_t":t0,"local_forward_t":t1,"saved":t0-t1},
                 **score_card(shape,bits,j,t1,q,"local output DFS",low_split=l,prefix_bits=k))
        result.append(row)
        print(json.dumps(row),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selftest",action="store_true")
    p.add_argument("--g10",type=Path)
    p.add_argument("--cases",type=Path,nargs="+")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.selftest: selftest()
    if a.cases:
        configure(a.g10)
        out=[]
        for path in a.cases:
            out+=probe(path,[(3,6,0),(5,6,0),(7,6,0),(7,5,1),(9,5,1),(13,5,1)])
            a.out.write_text(json.dumps(out,indent=2)+"\n")
