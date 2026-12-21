"""Audit unchanged FeMoCo data arrays, exact receipt gates, and scored cost."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("baseline", type=Path)
    a.add_argument("candidate", type=Path)
    a.add_argument("fcidump", type=Path)
    a.add_argument("receipt", type=Path)
    q = a.parse_args()
    assert sha(q.baseline) == "c8767f647a7db011ebb5e705064610443c2ec923e4e736461daa6c47be23901a"
    assert sha(q.fcidump) == "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
    with np.load(q.baseline, allow_pickle=False) as b, np.load(q.candidate, allow_pickle=False) as c:
        assert set(b.files) == set(c.files)
        diff = sorted(k for k in b.files if not np.array_equal(b[k], c[k]))
        assert diff == ["U", "angle_words"]
        n = b["U"].shape[-1]
        m = np.any(b["angle_words"] != c["angle_words"], axis=1)
        n1, n2 = int(m[:n].sum()), int(m[n:].sum())
    d = json.loads(q.receipt.read_text())
    m = d["metrics"]
    r = d["resources"]
    official = 3355599588.3155375
    previous = 1816550352.9351428
    assert d["status"] == "PASS" and d["verified_shots"] == 254464
    assert 0. <= m["error_1"] <= .020 and 0. <= m["error_2"] <= .020
    assert m["Lambda"] > 49 and m["E_gap"] > 3.914898 and m["gap_in_domain"]
    assert r["angles_qubits"] <= 128 and r["angles_within_cap"]
    derived = d["lambda_eff"] * d["toffoli_count"] * d["num_qubits"]
    assert math.isclose(derived, d["score"], rel_tol=1e-14)
    assert d["score"] < previous
    # Conditional bound for this exact stack and lambda: grant ANGLE
    # zero Toffolis and even forgive the angle-specific live registers.
    # This cannot bound differently sized or newly fitted factorizations.
    non_angle_t = sum(r[f"{part}_toffoli"] for part in
                      ("outer_state_prep", "inner_state_prep", "givens_rotations"))
    assert non_angle_t == r["heuristic_toffoli"]
    non_angle_floor = d["lambda_eff"] * non_angle_t * r["heuristic_qubits"]
    print(json.dumps({
        "scope": "FeMoCo byte and receipt audit, not a second full shot replay",
        "changed_archive_arrays": diff,
        "changed_one_body_rows": n1, "changed_two_body_rows": n2,
        "same_other_arrays": True,
        "archive_sha256": sha(q.candidate), "receipt_sha256": sha(q.receipt),
        "fcidump_sha256": sha(q.fcidump),
        "score": d["score"], "speedup_vs_s14": official / d["score"],
        "fractional_cost_reduction_vs_r17": (previous - d["score"]) / previous,
        "relative_to_thirty_x_cap": 30 * d["score"] / official,
        "frozen_stack_zero_angle_floor": non_angle_floor,
        "frozen_stack_zero_angle_ratio_to_target": 30 * non_angle_floor / official,
    }, indent=2))

if __name__ == "__main__":
    main()
