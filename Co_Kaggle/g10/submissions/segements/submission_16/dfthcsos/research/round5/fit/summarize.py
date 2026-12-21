"""Summarize the matched FeMoCo R24 relocation experiment; never compute a score."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import math

GATE=.02
ARMS=("early", "fixed", "cross-only", "lattice", "cross-only-requantized", "lattice-requantized")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def analyze(out):
    official_path=out/"official-e2.json"
    verify=json.loads(official_path.read_text())
    assert len(verify)==len(ARMS), "Unexpected word evaluation count"
    measures={}
    for arm,official in zip(ARMS,verify,strict=True):
        base=out/arm
        receipt=json.loads((base/"receipt.json").read_text())
        archive_digest=digest(base/"diagnostic_seed.npz")
        assert archive_digest==official["diagnostic_npz_sha256"]
        if "diagnostic_npz_sha256" in receipt:
            assert archive_digest==receipt["diagnostic_npz_sha256"]
        m=official["metrics"]
        e=float(m["error_2"])
        if not math.isclose(e,receipt["e2_ha"],rel_tol=2e-10,abs_tol=2e-10):
            raise ValueError(f"{arm} independent word E2 mismatch")
        if list(official["shape"])!=[24,25,18] or int(official["bits"])!=int(out.name[1:]):
            raise ValueError(f"{arm} unexpected shape or precision")
        measures[arm]={"official_e2_ha":e, "folds_above_e2_gate":e/GATE,
                       "absolute_e2_parity_delta_ha":abs(e-receipt["e2_ha"]),
                       "diagnostic_npz_sha256":archive_digest,"seconds_uncontrolled":receipt["seconds"],
                       "official_e2_pass":e<=GATE}
        for name in ("tested_swaps","accepted_swap_operations","changed_orbital_rows"):
            if name in receipt:
                measures[arm][name]=receipt[name]
        if arm.endswith("-requantized"):
            prefix=arm.removesuffix("-requantized")
            fit=json.loads((out/f"{prefix}-continuous.json").read_text())
            history=fit["history"]
            assert history[-1]["step"]==350 and fit["projected_rank"]==440
            assert math.isclose(history[0]["exact_e2_mHa"]/1000,measures[prefix]["official_e2_ha"],
                                rel_tol=2e-9,abs_tol=2e-9)
            # Round only this identity-verified original run's declared output.
            assert receipt["fit_seed_sha256"]==digest(out/f"{prefix}-continuous.npz")
            measures[arm]["continuous_exact_e2_ha"]=history[-1]["exact_e2_mHa"]/1000
            measures[arm]["continuous_seed_e2_ha"]=receipt["continuous_seed_e2_ha"]
            # This is actually angular rounding with unchanged coefficients, not a pure word-only fit.
            measures[arm]["rounded_without_refit_e2_ha"]=receipt["trajectory"][0]["e2_ha"]
    def delta(a,b):
        x,y=(measures[n]["official_e2_ha"] for n in (a,b))
        return {"absolute_lower_e2_ha":y-x,"percent_lower_e2":100*(y-x)/y}
    return {
        "RBC":[24,25,18], "bits":int(out.name[1:]),"official_word_receipt_sha256":digest(official_path),
        "measurements":measures,
        "cross_only_vs_lattice_four_sweeps":delta("cross-only","lattice"),
        "cross_only_vs_fixed_four_sweeps":delta("cross-only","fixed"),
        "relocation_vs_lattice_after_matched_continuation":delta("cross-only-requantized","lattice-requantized")
    }

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("runs",type=Path,nargs="+")
    a=p.parse_args()
    output={"scope":"Unchanged FeMoCo E2 word diagnostics. No circuits, score, or claim about unrelated data.",
            "gate_E2_ha":GATE,
            "seed_protocol":"one linked-diagonal/cross greedy pass plus one replacement pass; RNG 839",
            "matched_protocol":"4 block sweeps then, where applicable, equal 350 projected rank-440 L-BFGS iterations + identical 4 native lattice sweeps; iteration count is matched, not wall time",
            "runs":[analyze(path) for path in a.runs]}
    a.out.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps(output,indent=2,allow_nan=False))
