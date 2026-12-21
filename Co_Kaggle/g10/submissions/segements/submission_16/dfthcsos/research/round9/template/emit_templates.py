"""Emit and check exact dirty-XOR semantics of the original fixed FeMoCo diagnostic words."""
import argparse, json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from prefix_dfs import build_cached_prefix
from check_words import check

def run(input_path, output_path):
    with np.load(input_path, allow_pickle=False) as archive:
        words=archive["actual"]
        bits=int(archive["bits"])
    output_path.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output_path/"submission.npz",angle_words=words)
    t=[];q=[]
    for i,delta in enumerate(batch_deltas(words,7)):
        circuit=build_cached_prefix(delta,bits,6,0,compress_output=True)
        t.append(circuit.operation_statistics().num_toffoli_like);q.append(circuit.num_qubits)
        circuit.to_file(output_path/f"angle_k_{i}.kmb",format="kmb")
    check(output_path,seed=90347)
    print(json.dumps({"forward_T":sum(t),"peak_ANGLE_Q":max(q),"semantic_check":"PASS"}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.input,a.output)
