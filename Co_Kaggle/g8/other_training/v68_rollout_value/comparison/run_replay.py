"""Reproduce all five V68 score captures in an isolated fresh output directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"collector"))
from run_panel import read_manifest


def combine(parent, output, data=HERE.parent/"data/prospective"):
    """Fail on omitted/extra/shuffled captures and receipt mismatches."""
    payload = (data/"pairs.jsonl").read_bytes()
    source = [json.loads(line) for line in payload.splitlines()]
    result, receipts = [], []
    keys=("case","layout","weather","date","tick","ahu","incumbent","challenger","x")
    for case in read_manifest():
        name = case["case"]
        proof = json.loads((parent/name/"replay_receipt.json").read_text())
        if (proof["case"] != name or proof["original_pair_file_sha256"] != hashlib.sha256(payload).hexdigest() or
            not proof["every_parent_action_matched_pristine_v68"] or not proof["exact_features_and_incumbent_horizon_sums"]):
            raise ValueError(f"{name}: unverified source")
        if proof["original_case_receipt_sha256"] != hashlib.sha256((data/"receipts"/f"{name}.json").read_bytes()).hexdigest():
            raise ValueError(f"{name}: source receipt mismatch")
        captured=[json.loads(line) for line in (parent/name/"scores.jsonl").read_text().splitlines()]
        expected=[r for r in source if r["case"]==name]
        if len(captured) != len(expected) or len(captured) != proof["captured_pairs"]:
            raise ValueError(f"{name}: wrong capture count")
        for a,b in zip(captured,expected):
            if any(a[k]!=b[k] for k in keys):
                raise ValueError(f"{name}: sample key or decision-feature mismatch")
        result.extend(captured)
        receipts.append(proof)
    if len(result)!=len(source):
        raise ValueError("unassigned samples")
    output.mkdir(parents=True,exist_ok=True)
    (output/"original_scores.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in result),encoding="utf-8")
    (output/"replay_receipts.json").write_text(json.dumps(receipts,indent=2,allow_nan=False)+"\n")
    print(f"{len(result)} scores with {sum(r['parent_ticks'] for r in receipts)} pristine action checks")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--out",type=Path,required=True,help="new directory")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
    for case in read_manifest():
        subprocess.run([sys.executable,str(HERE/"replay_original.py"),"--repo",str(args.repo.resolve()),
                        "--case",case["case"],"--out",str(args.out/case["case"])],check=True,env=env)
    combine(args.out,args.out)


if __name__ == "__main__":
    main()
