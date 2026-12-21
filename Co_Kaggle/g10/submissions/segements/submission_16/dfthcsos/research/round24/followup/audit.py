"""Audit the candidate's actual word metrics against emitted ANGLE resources."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from dfthcsos.verify import evaluate_words, load_inputs, rejection_reason, resource_costs, score_from_metrics
from kickmix import Circuit

S14=3355599588.3155375
CAP=S14/(1.851791184745198+3.)
ARCHIVE="bd8b8499ae309c4b940a14d577499f8877a15c2e2edada2057b26db0f083065d"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("circuits",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--archive-sha",default=ARCHIVE);p.add_argument("--forward",type=int,default=8865);a=p.parse_args()
    digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest(a.archive)==a.archive_sha
    d=dict(np.load(a.archive,allow_pickle=False)); inputs=load_inputs(a.archive)
    verify_tab=np.load(a.circuits/"submission.npz",allow_pickle=False)["angle_words"]
    np.testing.assert_array_equal(verify_tab,d["angle_words"])
    bits=int(d["bits"])
    fs=sorted(a.circuits.glob("angle_k_*.kmb"),key=lambda f:int(f.stem.split("_")[-1]))
    circuits=[Circuit.from_file(f,format="kmb") for f in fs]
    counts=[c.operation_statistics().num_toffoli_like for c in circuits]
    assert sum(counts)==a.forward
    resources=resource_costs(inputs,circuits,bits,2*sum(counts))
    m=evaluate_words(inputs,d["angle_words"],d["tree_edges"],bits)
    conditional_cost=m["lambda_eff"]*resources["toffoli"]*resources["qubits"]
    final=score_from_metrics(m,resources)
    assert math.isinf(final) and conditional_cost<CAP
    assert resources["angles_qubits"]<=128
    out=dict(archive_sha256=a.archive_sha,ANGLE_file_hashes={f.name:digest(f) for f in fs},
        exact_forward_Toffolis=counts,metrics=m,resources=resources,
        analytic_pre_rejection_cost=conditional_cost,
        analytic_pre_rejection_speedup=S14/conditional_cost,round_cap=CAP,
        official_score="",pass_accuracy=False,first_verifier_rejection=rejection_reason(m,resources),
        scope="Pinned word kernel and actual emitted resource audit; separate dirty lookup replay receipt, no full official acceptance.")
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in out.items() if k not in ("ANGLE_file_hashes","resources")},flush=True)

if __name__=="__main__":
    main()
