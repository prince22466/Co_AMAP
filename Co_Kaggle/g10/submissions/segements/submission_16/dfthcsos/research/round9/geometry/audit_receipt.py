"""Audit unchanged FeMoCo receipt, bytes, words and costs; does not replay shots."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.circuits import (
    SHOTS_PER_ADDRESS, circuit_costs, load_circuits, submission_sha256,
)
from dfthcsos.scoreinfra.reference import fcidump_sha256
from dfthcsos.verify import (
    evaluate_words, load_inputs, rejection_reason, resource_costs, score_from_metrics,
)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def audit(path, receipt_path, manifest_path, baseline_path, fcidump):
    result, manifest, baseline = [
        json.loads(p.read_text()) for p in (receipt_path, manifest_path, baseline_path)
    ]
    assert result["status"] == baseline["status"] == "PASS"
    assert fcidump_sha256(fcidump) == (manifest["fcidump_sha256"], 128128348)
    assert SHOTS_PER_ADDRESS == manifest["shots_per_address"] == 64
    for name, info in manifest["artifacts"].items():
        assert (path/name).stat().st_size == info["size"]
        assert sha(path/name) == info["sha256"]
    model = path/"submission.npz"
    with np.load(model, allow_pickle=False) as d:
        edges, words = d["tree_edges"], d["angle_words"]
    family = load_circuits(path)
    assert len(family) == result["num_circuits"]
    assert submission_sha256(family, model, edges) == result["submission_sha256"]
    inp = load_inputs(model)
    r,b,c = map(int, inp.w.shape)
    assert len(words) == 76+r*b
    assert result["verified_shots"] == len(words)*SHOTS_PER_ADDRESS
    metrics = evaluate_words(inp, words, edges, result["brot"])
    for k in metrics:
        np.testing.assert_allclose(metrics[k], result["metrics"][k], atol=2e-10, rtol=2e-12)
    cost = circuit_costs(family)
    assert sum(x["num_instructions"] for x in cost) == result["num_ops"]
    assert sum(x["reaction_depth"] for x in cost) == result["reaction_depth"]
    stat_t = sum(x["max_magic"] for x in cost)
    assert stat_t == result["resources"]["angles_toffoli_per_pass"]
    res = resource_costs(inp, family, result["brot"], 2*stat_t)
    assert res == result["resources"]
    assert rejection_reason(metrics, res) is None
    score = score_from_metrics(metrics, res)
    np.testing.assert_allclose(score, result["score"], atol=1e-5, rtol=2e-12)
    return dict(scope=__doc__, shape=[r,b,c], verified_manifest_files=len(manifest["artifacts"]),
                fcidump_sha256=manifest["fcidump_sha256"],
                canonical_submission_sha256=result["submission_sha256"],
                audited_recorded_shots=result["verified_shots"], metrics=metrics, score=score,
                angle_peak_qubits=res["angles_qubits"], scored_qubits=res["qubits"],
                static_forward_toffoli=stat_t, scored_toffoli=res["toffoli"],
                baseline_score=baseline["score"], ratio=baseline["score"]/score,
                thirty_x_cap=baseline["score"]/30, multiple_over_cap=30*score/baseline["score"])

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("family","receipt","manifest","baseline","fcidump"):
        p.add_argument(name, type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    res=audit(a.family,a.receipt,a.manifest,a.baseline,a.fcidump)
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    print(json.dumps(res))
