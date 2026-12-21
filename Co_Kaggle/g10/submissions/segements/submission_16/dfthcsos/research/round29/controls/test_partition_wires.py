"""Nonidentity low/high crossing with correct dirty XOR, padding and undo."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from partition_wires import build,price,permute_address,permute_table,bit_table,batch_deltas,check


def main():
    rng=np.random.default_rng(515262)
    words=rng.integers(0,128,(2353,9),dtype=np.int64)
    words[1]=0;words[2048]=0;words[-1]=0
    with TemporaryDirectory() as td:
        out=Path(td)
        np.savez_compressed(out/"submission.npz",angle_words=words)
        for i,delta in enumerate(batch_deltas(words,5)):
            order=list(range(12))
            a,b=((0,10),(4,7))[i%2]
            order[a],order[b]=order[b],order[a]
            high=(1,3,2,0,4)
            c=build(delta,7,6,1,high,order)
            p=price(permute_table(permute_address(bit_table(delta,7),order),6,high),6,1)
            assert p==(c.operation_statistics().num_toffoli_like,c.num_qubits)
            c.to_file(out/f"angle_k_{i}.kmb",format="kmb")
        check(out,seed=52144)

if __name__=="__main__":
    main()
