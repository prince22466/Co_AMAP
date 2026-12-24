"""Apply the frozen main fresh models to the separately captured mixed addendum."""
import argparse
import hashlib
import json
from pathlib import Path
from train_residual import HERE, read, canonical_hash, evaluate
from train_ranker import evaluate as evaluate_ranker


def run(data, out):
    rows=read(data)
    if not rows or any(r["split"]!="holdout" or r["load"]!="mixed" for r in rows):
        raise ValueError("this diagnostic requires the observed mixed holdout pairs only")
    summary=json.loads((Path(data).parent/"capture_summary.json").read_text())
    if any(v["pairs"]!=sum(r["case"]==c for r in rows) for c,v in summary.items()):
        raise ValueError("addendum summary mismatch")
    models=HERE/"results/fresh"
    residual_data=read(HERE/"data/pairs.jsonl")
    dev=[r for r in residual_data if r["split"]=="train"]
    layouts={r["layout"] for r in dev}
    num_path=models/"model.json"; rank_path=models/"ranker_model.json"
    num=json.loads(num_path.read_text()); rank=json.loads(rank_path.read_text())
    sig=canonical_hash(dev)
    if num["training_sha256"]!=sig or rank["training_sha256"]!=sig:
        raise ValueError("frozen main model training signature mismatch")
    head=num["heads"]["10"]
    report={"scope":"separate activation-selected mixed-load extrapolation diagnostic; no fitting or tuning",
            "mixed_train_pairs":0,"mixed_holdout_pairs":len(rows),
            "planned_case_counts":{c:v["pairs"] for c,v in summary.items()},
            "original_main_model_sha256":hashlib.sha256(num_path.read_bytes()).hexdigest(),
            "original_main_ranker_sha256":hashlib.sha256(rank_path.read_bytes()).hexdigest(),
            "numerical":evaluate(rows,10,head,layouts),
            "probability_ranker":evaluate_ranker(rank["heads"]["10"],rows,10,head,layouts),
            "promotion":"not accepted: no mixed training coverage or long-horizon validation"}
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE/"data/mixed_addendum/pairs.jsonl")
    p.add_argument("--out",type=Path,default=HERE/"results/mixed_addendum/report.json")
    a=p.parse_args()
    r=run(a.data,a.out)
    for k in ("numerical","probability_ranker"):
        print(k,{name:(v["switches"],v["correct_min_loss_choices"],v["mean_total_change"]) for name,v in r[k]["choices"].items()})
