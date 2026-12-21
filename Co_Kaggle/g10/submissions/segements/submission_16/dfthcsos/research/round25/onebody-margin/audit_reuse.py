"""Audit an E1-shift-only continuation against the identical exact word table."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs, evaluate_words, score_from_metrics, rejection_reason

BASE=3355599588.3155375
CAP=BASE/4.851791184745198


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("earlier",type=Path);p.add_argument("new",type=Path)
    p.add_argument("earlier_receipt",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    d=dict(np.load(a.new,allow_pickle=False));old=dict(np.load(a.earlier,allow_pickle=False))
    rt=json.loads(a.earlier_receipt.read_text())
    assert digest(a.earlier)==rt["archive_sha256"]
    fixed=("angle_words","W","U","tree_edges","H1_I","Hsym_lower","bits")
    for k in fixed: np.testing.assert_array_equal(d[k],old[k])
    res=rt["lookup"]["official_static_resource_accounting"]
    m=evaluate_words(load_inputs(a.new),d["angle_words"],d["tree_edges"],int(d["bits"]))
    assert rt["word_metrics"]["error_2"]==m["error_2"]
    cost=m["lambda_eff"]*res["toffoli"]*res["qubits"]
    assert cost<CAP and m["error_1"]<=.02 and m["error_2"]>.02
    assert np.isinf(score_from_metrics(m,res))
    o=dict(source_archive_sha256=digest(a.earlier),candidate_archive_sha256=digest(a.new),
        source_exact_lookup_receipt_sha256=digest(a.earlier_receipt),unchanged_keys=list(fixed),
        reused_checks=rt["lookup"]["checks"],word_metrics=m,resources=res,
        conditional_cost=cost,conditional_ratio=BASE/cost,round_cap=CAP,
        round_budget_margin=1-cost/CAP,verifier_word_rejection=rejection_reason(m,res),
        scope="Part-level audit with byte-identical prior checked words and layout. Not a full official run.")
    a.out.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n")
    print(o,flush=True)
if __name__=="__main__":
    main()
