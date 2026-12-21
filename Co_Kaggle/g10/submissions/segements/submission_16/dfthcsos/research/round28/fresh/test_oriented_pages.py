"""Known-answer nonidentity logical-wire orders with dirty XOR and undo."""
from pathlib import Path
import tempfile
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from compact_qrom import bit_table
from oriented_pages import build,permute_table
from paired_price import price
from check_words import check


def main():
    rng=np.random.default_rng(952167)
    for n,J in ((2169,5),(2322,4)):
        w=rng.integers(0,128,(n,2*J-1),dtype=np.int64)
        w[73]=0;w[-1]=0
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            np.savez_compressed(out/"submission.npz",angle_words=w)
            for i,delta in enumerate(batch_deltas(w,J)):
                order=(3,1,4,0,2) if i%2==0 else (1,4,0,2,3)
                K=1+int(i%2==0)
                c=build(delta,7,6,K,order)
                T,Q=price(permute_table(bit_table(delta,7),6,order),6,K)
                assert (c.operation_statistics().num_toffoli_like,c.num_qubits)==(T,Q)
                c.to_file(out/f"angle_k_{i}.kmb",format="kmb")
            check(out,seed=52144)

if __name__=="__main__":
    main()
