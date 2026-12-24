"""Audit scalar loss prediction and native action ranking on a frozen blind panel.

A nonnegative train-only gain puts the native scalar proxy in the same units
as measured total change. It cannot provide measured component predictions.
This script does not train, select, or alter the distribution controller.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from train_distribution import (
    HERE, EPS, HORIZONS, canonical_hash, has, hrows, load_corpus, macro,
    score_delta, state_groups, target_key,
)


def freeze_scale(dev):
    if not dev or any(row["split"] != "train" for row in dev):
        raise ValueError("native scale requires only development")
    out = {}
    for h in HORIZONS:
        rows = hrows([r for r in dev if has(r, h)], h)
        if not rows:
            out[str(h)] = {"scale": None, "pairs": 0}
            continue
        x = np.asarray([score_delta(r) for r in rows])
        y = np.asarray([sum(r[target_key(h)]) for r in rows])
        denom = float(macro(rows, x*x))
        slope = max(0., float(macro(rows, x*y))/denom) if denom > 0 else 0.
        out[str(h)] = {"scale": slope, "pairs": len(rows),
                       "states": len(state_groups(rows))}
    return {"train_sha256": canonical_hash(dev), "native_scales": out}


def weak_order(pred, actual):
    """Include the emitted action at (0,0); true ties are not identifiable."""
    correct = wrong = tied = equivalent = 0
    for i, j in itertools.combinations(range(len(pred)), 2):
        dy, dp = actual[i]-actual[j], pred[i]-pred[j]
        if abs(dy) <= EPS:
            equivalent += 1
        elif abs(dp) <= EPS:
            tied += 1
        elif np.sign(dp) == np.sign(dy):
            correct += 1
        else:
            wrong += 1
    return dict(correct=correct, wrong=wrong, predicted_tie=tied,
                equivalent_measured=equivalent)


def comparisons(rows, details, slope, h, receipts):
    if not rows: return {"states": 0}
    data = {(d["state_id"], d["candidate_id"]): d for d in details}
    gr = [g for g in state_groups(rows) if all(has(rows[i], h) for i in g)]
    rr = hrows([rows[i] for g in gr for i in g], h)
    if not rr: return {"states": 0}
    ds = [data[(r["state_id"], r["candidate_id"])] for r in rr]
    raw = np.asarray([score_delta(r) for r in rr])
    actual = np.asarray([sum(r[target_key(h)]) for r in rr])
    learned = np.asarray([sum(d["mean"]) if d["mean"] is not None else np.nan for d in ds])
    key = {10: "outcome_10", 48: "outcome_48", "opening": "next_opening"}[h]
    ev = []
    for r in rr:
        evidence = receipts[(r["state_id"], r["candidate_id"])]
        o = evidence[key]
        den = o["relative_to_incumbent_total"]
        if not np.allclose(np.array(o["delta"][:3])/den, r[target_key(h)], rtol=1e-12, atol=1e-14):
            raise ValueError("physical and model labels disagree")
        ev.append(o)
    masks = np.isfinite(learned)
    mr = [r for r, valid in zip(rr,masks) if valid]
    met = {"points": len(mr)}
    if mr:
        met.update(learned_total=float(macro(mr, np.abs(learned[masks]-actual[masks]))),
                   zero_total=float(macro(mr, np.abs(actual[masks]))),
                   calibrated_native_total=None if slope is None else float(
                      macro(mr, np.abs(raw[masks]*slope-actual[masks]))))
    rankings = {}; choices = {}
    for name,pred in (("native_raw",raw),("learned_mean",learned)):
        stats = {"correct":0,"wrong":0,"predicted_tie":0,"equivalent_measured":0}
        for g in state_groups(rr):
            if not np.isfinite(pred[g]).all():continue
            val = weak_order(np.r_[0.,pred[g]], np.r_[0.,actual[g]])
            for k,v in val.items():stats[k]+=v
        rankings[name] = stats
    for rule in ds[0]["choices"]:
        states = []; denom = []; changes = []; safety = []
        for g in state_groups(rr):
            chosen = [i for i in g if ds[i]["choices"][rule]]
            if len(chosen)>1:raise ValueError("too many choices")
            i = chosen[0] if chosen else g[0]
            o = ev[i]; b = np.asarray(o["incumbent"]);delta = np.asarray(o["delta"]) if chosen else np.zeros_like(b)
            if any(ev[j]["incumbent"] != o["incumbent"] for j in g):raise ValueError("matched control mismatch")
            states.append(rr[g[0]]);denom.append(b);changes.append(delta)
            if h == "opening":
                e = receipts[(rr[i]["state_id"], rr[i]["candidate_id"])]["safety"]
                fields = ("cold_room_steps","hot_room_steps","worst_cold_K","worst_hot_K")
                entry = {"case":rr[i]["case"],"state_id":rr[i]["state_id"],"switched":bool(chosen)}
                for window in ("full","opening_first_hour"):
                    a = e["challenger" if chosen else "incumbent"][window];inc = e["incumbent"][window]
                    entry[window] = {k: {"incumbent":inc[k],"chosen":a[k]} for k in fields}
                safety.append(entry)
        delta = macro(states, np.asarray(changes)); base = macro(states, np.asarray(denom))
        choices[rule] = dict(equal_case_state_incumbent_totals=base.tolist(),
            equal_case_state_absolute_deltas=delta.tolist(),
            weighted_total_delta=float(sum(delta[:3])),
            electric_plus_gas_kwh_delta=float(sum(delta[3:5])),
            electric_plus_gas_kwh_ratio_delta=float(sum(delta[3:5])/sum(base[3:5])) if sum(base[3:5])>0 else None)
        if safety:choices[rule]["occupied_room_safety"]=safety
    return {"states":len(state_groups(rr)), "pairs":len(rr), "normalized_total_mae":met,
            "state_pair_order_including_incumbent":rankings, "measured_choice_outcomes":choices}


def audit(prior3,prior4,data,base_path,model_dir):
    base = json.loads(base_path.read_text())
    model = json.loads((model_dir/"model.json").read_text())
    report = json.loads((model_dir/"report.json").read_text())
    dev, blind, _ = load_corpus(prior3,prior4,data)
    if not blind or canonical_hash(dev) != base["train_sha256"] or base["train_sha256"] != model["train_sha256"]:
        raise ValueError("frozen development signature mismatch")
    if report["fresh_sha256"] != hashlib.sha256(data.read_bytes()).hexdigest():
        raise ValueError("fresh data signature mismatch")
    evidence = {}
    for c in sorted({r["case"] for r in blind}):
        rows = json.loads((data.parent/"receipts"/f"{c}.json").read_text())["rows"]
        for e in rows:
            if e["components"] != ["energy","carbon","comfort","electric_kwh","gas_kwh","cold","hot"]:
                raise ValueError("unexpected physical audit units")
            evidence[(e["state_id"], e["candidate_id"])]=e
    scores={}
    for h in HORIZONS:
        details=report["heldout"][str(h)].get("details",[])
        scores[str(h)]=comparisons(blind,details,base["native_scales"][str(h)]["scale"],h,evidence)
    return dict(train_sha256=base["train_sha256"], fresh_sha256=report["fresh_sha256"],
        benchmark_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(), horizons=scores,
        physical_columns=["weighted_energy_cost","weighted_carbon","weighted_discomfort","electric_kwh","gas_kwh","cold_room_steps","hot_room_steps"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior3",type=Path,default=HERE.parent/"campaign3/data/pairs.jsonl")
    p.add_argument("--prior4",type=Path,default=HERE.parent/"campaign4/data/pairs.jsonl")
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,default=HERE/"results")
    p.add_argument("--fit-only",action="store_true")
    args=p.parse_args()
    base=args.model_dir/"native_scale.json"
    if args.fit_only:
        dev,_,_=load_corpus(args.prior3,args.prior4,args.data,fit_only=True)
        args.model_dir.mkdir(exist_ok=True,parents=True)
        base.write_text(json.dumps(freeze_scale(dev),indent=2,allow_nan=False)+"\n")
    else:
        out=audit(args.prior3,args.prior4,args.data,base,args.model_dir)
        (args.model_dir/"isolated_comparison.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
