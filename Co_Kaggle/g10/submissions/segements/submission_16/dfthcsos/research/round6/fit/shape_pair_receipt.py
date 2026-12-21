"""Summarize the matched FeMoCo R24/R27 E2 shape comparison and cross-check parity."""
import argparse
import hashlib
import json
from pathlib import Path
import math


def data(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(p, frozen):
    start=data(p/"start/receipt.json")
    rounded=data(p/"rounding.json")[0]
    native=data(p/"b6-native4/receipt.json")
    official=data(p/"official-e2.json")
    n=int(native["bits"])
    final=p/"b6-native4/diagnostic_seed.npz"
    key=sha(final)
    bins=rounded["rounding"]
    diagnostics=[
        ("native_greedy",n,start["e2_ha"],sha(p/"start/diagnostic_seed.npz")),
        *[("round_then_refit_once",r["bits"],r["one_sweep_e2_ha"],r["archive_sha256"]) for r in bins],
        ("round_then_polish_four",n,native["e2_ha"],key),
    ]
    if len(official)!=len(diagnostics):
        raise ValueError(f"{p.name}: wrong number of official word reports")
    matched=[]
    for (stage,bits,e2,digest), row in zip(diagnostics,official,strict=True):
        if (row["diagnostic_npz_sha256"]!=digest or row["bits"]!=bits
            or row["shape"]!=native["shape"]):
            raise ValueError(f"{p.name}: not the same archive")
        observed=float(row["metrics"]["error_2"])
        if not math.isclose(observed,e2,abs_tol=2e-10,rel_tol=0.0):
            raise ValueError(f"{p.name}/{bits}: {e2} != {observed}")
        matched.append({"stage":stage,"bits":bits,"expected_e2_ha":e2,
                        "official_e2_ha":observed,"archive_sha256":digest,
                        "official_word_accuracy_pass":row["official_word_accuracy_pass"]})
    r,b,c=native["shape"]
    arm={"shape":native["shape"],"represented_pair_rows":r*b,"channel_rank_cap":r*c,
        "continuous_e2_ha":rounded["continuous_e2_ha"],"rounding_details":bins,"word_checks":matched}
    if p.name in frozen:
        f=frozen[p.name]
        e2=native["e2_ha"]
        if not math.isclose(e2,f["actual_e2"],abs_tol=2e-10,rel_tol=0):
            raise ValueError("fixed dictionary witness evaluated mismatching archive")
        arm["frozen_dictionary_bounds"]={k:f[k] for k in ("actual_e2","unstructured_lower","psd_ranked_lower",
            "grouped_lower","orthogonality_fro","dictionary_projection_fro")}
    return arm


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("root",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--frozen",type=Path)
    c=a.parse_args()
    names=("r24-b25-c18","r27-b23-c16")
    frozen={} if not c.frozen else dict(zip(names,(json.loads(x) for x in c.frozen.read_text().splitlines()),strict=True))
    arms=[case(c.root/p,frozen) for p in names]
    if len({r["channel_rank_cap"] for r in arms})!=1:
        raise ValueError("not a matched capacity")
    r24,r27=arms
    def pct(a,b):
        return 100*(b-a)/a
    differences={"continuous_pct":pct(r24["continuous_e2_ha"],r27["continuous_e2_ha"]),
                 "native_six_bit_final_pct":pct(r24["word_checks"][-1]["official_e2_ha"],
                                                r27["word_checks"][-1]["official_e2_ha"])}
    result={"scope":"FeMoCo exact two-body word-only comparison; no circuit or official score.",
            "protocol":{"bits_at_initialization":6,"init_seed":839,"pursuit_sweeps_including_first":2,
                        "rank":440,"continuous_max_iterations":200,"native_continuation_sweeps":4,
                        "e2_limit_ha":0.020},"arms":arms,"r27_minus_r24":differences}
    with c.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False);f.write("\n")


if __name__=="__main__":
    main()
