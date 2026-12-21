"""Measure standalone FeMoCo word metrics, resources, and exact dirty lookup."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np
from teacher_union import costs, sha
import emit_check
from dfthcsos.verify import evaluate_words, load_inputs, score_from_metrics, rejection_reason

BASE=3355599588.3155375
CAP=BASE/4.851791184745198


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    d=dict(np.load(a.archive,allow_pickle=False))
    bits=int(d["bits"]); fixed=load_inputs(a.archive)
    table=d["angle_words"];np.testing.assert_array_equal(table,d["actual"])
    resources=costs(table,d["W"].shape,bits)
    card=resources[0]
    plan=dict(optimized_archive_sha256=sha(a.archive),
              unchanged_circuit_shape=list(d["W"].shape),
              resources=[card])
    dest=a.out/"plan.json"
    dest.write_text(json.dumps(plan,indent=2,allow_nan=False)+"\n")
    subprocess.run([sys.executable,str(Path(emit_check.__file__)),str(a.archive),
                    str(dest),"polished",str(a.out/"circuits")],check=True)
    lo=json.loads((a.out/"circuits"/"lookup.json").read_text())
    actual=lo["official_static_resource_accounting"]
    metrics=evaluate_words(fixed,table,d["tree_edges"],bits)
    score=score_from_metrics(metrics,actual)
    cost=metrics["lambda_eff"]*actual["toffoli"]*actual["qubits"]
    receipt=dict(archive_sha256=plan["optimized_archive_sha256"],
        scope="Part-level unchanged word kernel and dirty lookup; no full official verification.",
        word_metrics=metrics,lookup=lo,E1_limit_Ha=.02,E2_limit_Ha=.02,
        E1_pass=metrics["error_1"]<=.02,E2_pass=metrics["error_2"]<=.02,
        cost_before_chemistry_rejection=cost,conditional_ratio=BASE/cost,within_round_cost=cost<=CAP,
        round_budget=CAP,reason_for_static_word_rejection=rejection_reason(metrics,actual),
        original_word_kernel_score=(score if math.isfinite(score) else None))
    (a.out/"audit.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(metrics,cost,receipt["conditional_ratio"],receipt["reason_for_static_word_rejection"],flush=True)

if __name__=="__main__":
    main()
