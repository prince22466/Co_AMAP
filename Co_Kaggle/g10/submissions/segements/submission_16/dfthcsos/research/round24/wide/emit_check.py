"""Emit and verify the exact fixed-FeMoCo diagnostic lookup, not a submission."""
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import read_circuit_family
from dfthcsos.verify import load_inputs, resource_costs
from prefix_dfs import build_cached_prefix
from compact_qrom import bit_table
from rebase_lookup import quotient_rebase, int_words, wrap
from check_words import check
from teacher_union import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("measured_plan",type=Path)
    parser.add_argument("arm")
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    rs=json.loads(a.measured_plan.read_text())
    row=rs["arms"][a.arm] if "arms" in rs else dict(
        archive_sha256=rs["optimized_archive_sha256"],shape=rs["unchanged_circuit_shape"],
        resources=rs["resources"])
    assert sha(a.archive)==row["archive_sha256"]
    card=row["resources"][0]
    with np.load(a.archive,allow_pickle=False) as d:
        table=d["actual"]
        bits=int(d["bits"])
        has_physical_parameters="H2_I" in d.files
    j,l,k=map(card.__getitem__,("J","L","K"))
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/"submission.npz",angle_words=table)
    out=[]
    for idx,delta in enumerate(batch_deltas(table,j)):
        q,ops,_=quotient_rebase(bit_table(delta,bits),l)
        circuit=wrap(build_cached_prefix(int_words(q,bits),bits,l,k,compress_output=True),ops)
        circuit.to_file(a.out/f"angle_k_{idx}.kmb",format="kmb")
        out.append([int(circuit.operation_statistics().num_toffoli_like),int(circuit.num_qubits)])
    assert sum(v[0] for v in out)==card["angle_T_pass"]
    assert max(v[1] for v in out)==card["angle_width"]
    check(a.out,seed=52144)
    receipt=dict(archive_sha256=sha(a.archive),shape=row["shape"],bits=bits,
                 selected_exact_resources=card,batches=out,
                 checks=len(out)*8*(1<<(len(table)-1).bit_length()),
                 scope="Exact angle words only. No official chemistry/score promotion.")
    if has_physical_parameters:
        audit=resource_costs(load_inputs(a.archive),read_circuit_family(a.out),bits,2*card["angle_T_pass"])
        assert audit["toffoli"]==card["total_T"] and audit["qubits"]==card["total_Q"]
        assert audit["angles_qubits"]==card["angle_width"] and audit["angles_within_cap"]
        receipt["official_static_resource_accounting"]=audit
    (a.out/"lookup.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":
    main()
