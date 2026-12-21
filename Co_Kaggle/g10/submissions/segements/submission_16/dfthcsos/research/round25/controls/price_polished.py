"""Audit exact b7 one- and two-body words and select full-score resource inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs, evaluate_words, resource_costs, score_from_metrics
from kickmix import Circuit
from teacher_union import costs

TARGET=3355599588.3155375/(1.851791184745198+3.)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--circuits",type=Path)
    a=p.parse_args()
    d=dict(np.load(a.archive,allow_pickle=False)); ip=load_inputs(a.archive)
    bits=int(d["bits"]); tab=d["angle_words"]; edges=d["tree_edges"]
    metrics=evaluate_words(ip,tab,edges,bits)
    sha=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    result=dict(shape=list(ip.w.shape),archive_sha256=sha,metrics=metrics,
                scope="Word-only FeMoCo chemistry unless exact lookup receipt is supplied")
    if a.circuits is None:
        cards=costs(tab,ip.w.shape,bits)
        result["resources"]=[cards[0]]
        tq=cards[0]["total_T"]*cards[0]["total_Q"]
    else:
        lookup=json.loads((a.circuits/"lookup.json").read_text())
        assert lookup["archive_sha256"]==sha and lookup["checks"]>0
        np.testing.assert_array_equal(tab,np.load(a.circuits/"submission.npz")["angle_words"])
        fs=sorted(a.circuits.glob("angle_k_*.kmb"),key=lambda f:int(f.stem.split("_")[-1]))
        ci=[Circuit.from_file(f,format="kmb") for f in fs]
        forward=sum(c.operation_statistics().num_toffoli_like for c in ci)
        exact=resource_costs(ip,ci,bits,2*forward)
        result["exact_official_resources"]=exact
        result["confirmed_dirty_applications"]=lookup["checks"]
        result["joint_word_gates_pass"]=bool(np.isfinite(score_from_metrics(metrics,exact)))
        tq=exact["toffoli"]*exact["qubits"]
        result["scope"]="Unchanged word kernel and actual emitted lookups; no full verifier claim"
    result["measured_prerejection_cost"]=metrics["lambda_eff"]*tq
    result["rung_budget"]=TARGET
    result["pre_rejection_ratio"]=3355599588.3155375/result["measured_prerejection_cost"]
    result["resource_target_met"]=bool(result["measured_prerejection_cost"]<=TARGET)
    for k in ("metrics","pre_rejection_ratio","resource_target_met"):print(k,result[k],flush=True)
    a.out.write_text(json.dumps(dict(arms={"r25":result}),indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
