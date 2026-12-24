"""Re-read original V68 proxy rankings on frozen prospective parent trajectories.

No altered actions, no new fitting, no counterfactual forks. Capture only
already selected sample keys, while pristine original V68 validates actions
at each tick. Absolute incumbent labels must exactly reproduce.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "collector"))
import collect
from environment import snapshot

_ORIGINAL_MAKE_POLICIES = collect.make_policies


def save_instrumented_scores(nb, work, load_controller):
    """Reuse the original collector's dispatch hook; observe robust cost components."""
    def instrumented_load(version, *, path):
        if path != nb:
            doc = json.loads(path.read_text(encoding="utf-8"))
            cells = [c for c in doc["cells"] if c.get("cell_type") == "code" and
                     "class TransferPolicy(" in "".join(c["source"])]
            collect.check(len(cells) == 1, "unexpected policy notebook layout")
            src = "".join(cells[0]["source"])
            anchor = "        if term_scale > 0.0 and occ[self.horizon]:\n"
            collect.check(src.count(anchor) == 1, "ambiguous terminal-cost anchor")
            src = src.replace(anchor,
                              "        _observed_operating = total_cost.copy()\n" + anchor)
            anchor = "        return np.where(valid_cand, worst_cost, np.inf)\n"
            collect.check(src.count(anchor) == 1, "ambiguous robust-cost anchor")
            src = src.replace(anchor,
                "        self._observed_rollout = (_observed_operating.reshape(n_cand, 2), cost_mat.copy(), valid_cand.copy())\n" + anchor)
            cells[0]["source"] = src.splitlines(keepends=True)
            path.write_text(json.dumps(doc), encoding="utf-8")
        return load_controller(version, path=path)
    return _ORIGINAL_MAKE_POLICIES(nb, work, instrumented_load)


def robust_parts(d, j):
    operating, combined, valid = d["self"]._observed_rollout
    collect.check(bool(valid[j]), "candidate is not robust-feasible")
    cost = float(d["costs"][j])
    corner = int(np.argmax(combined[j]))
    collect.check(cost == combined[j, corner], "recorded cost disagrees with returned robust cost")
    return dict(
        corner=corner,
        operating=float(operating[j, corner]),
        terminal=float(combined[j, corner] - operating[j, corner]),
        operating_by_corner=operating[j].tolist(),
        total_by_corner=combined[j].tolist(),
    )


class ScoreReplay(collect.Branches):
    def __init__(self, args, work, rows, receipt):
        super().__init__(args, work)
        self.rows = rows
        self.receipt = receipt
        self.by_tick = {(r["tick"], r["ahu"]): (i, r) for i, r in enumerate(rows)}
        collect.check(len(self.by_tick) == len(rows), "repeated sample keys")
        self.scores = []

    def hook(self, d):
        inc = int(d["best_idx"])
        key = (self.tick, int(d["self"]._cur_ahu_idx))
        if key not in self.by_tick:
            return inc
        i, row = self.by_tick[key]
        collect.check(i == len(self.scores), "capture order mismatch")
        alt = collect.alternative(d, i)
        collect.check(alt is not None, "original sampled alternative missing")
        collect.check(d["labels"][inc] == row["incumbent"] and d["labels"][alt] == row["challenger"],
                      "template mismatch")
        observed_x = collect.features(d, inc, alt)
        collect.check(observed_x == row["x"], "decision features changed")
        cost = d["costs"]
        raw = int(np.argmin(cost))
        min_gain = float(d["self"].min_gain_frac)
        cutoff = float(cost[0] * (1-min_gain) - 1e-8)
        after_gate = 0 if raw != 0 and (not np.isfinite(cost[raw]) or cost[raw] >= cutoff) else raw
        collect.check(inc == after_gate, "original minimum-gain gate mismatch")
        collect.check(np.isfinite(cost[inc]) and np.isfinite(cost[alt]), "nonfinite original pair")
        ref = float(cost[0]) if np.isfinite(cost[0]) else None
        self.samples.append(row)
        keys = ("case","layout","weather","date","tick","ahu","incumbent","challenger")
        self.scores.append(dict(
            **{k: row[k] for k in keys},
            x=observed_x,
            score_incumbent=float(cost[inc]),
            score_challenger=float(cost[alt]),
            score_reference_p10=ref,
            score_challenger_minus_incumbent=float(cost[alt]-cost[inc]),
            incumbent_index=inc,
            challenger_index=alt,
            reference_template=d["labels"][0],
            raw_argmin_index=raw,
            raw_argmin_template=d["labels"][raw],
            min_gain_frac=min_gain,
            fallback_to_reference=raw != 0 and inc == 0,
            horizon_ticks=int(d["self"].horizon),
            incumbent_parts=robust_parts(d, inc),
            challenger_parts=robust_parts(d, alt),
            reference_parts=robust_parts(d, 0) if ref is not None else None,
        ))
        return inc  # original V68; NEVER emit a challenger here

    def build_outputs(self):
        collect.check(len(self.scores) == len(self.rows) == self.receipt["pairs"], "missing original score captures")
        comparison_ticks = 0
        for row, item, score in zip(self.rows, self.receipt["rows"], self.scores):
            base = self.trace[row["tick"]:]
            collect.check(row["tick"] == item["tick"] == score["tick"] and
                          row["ahu"] == item["ahu"] == score["ahu"], "base receipt join mismatch")
            collect.check(len(base) == item["matched_noop_steps"], "baseline length mismatch")
            collect.check(base[0]["end"] == item["actual_intervention_end"] and
                          base[-1]["end"] == item["actual_followthrough_end"], "baseline timestamp mismatch")
            for n in (10,48):
                collect.check(collect.rowsum(base[:n]).tolist() == item[f"outcome_{n}"]["incumbent"],
                              f"{n}-step absolute incumbent totals changed: {row['tick']}")
            opening = collect.verified_opening(base)
            if item["next_opening"] is not None:
                collect.check(opening == row["opening_tick"], "opening offset changed")
                collect.check(base[opening]["end"] == item["next_opening"]["opening_tick_end"],
                              "opening timestamp changed")
                collect.check(collect.rowsum(base).tolist() == item["next_opening"]["incumbent"], "opening baseline totals changed")
            else:
                collect.check(opening is None, "unexplained new opening")
            comparison_ticks += len(base)
        self.comparison_ticks = comparison_ticks
        # The reused parent replay will write a temp collection-format receipt.
        # Its reported labels are the original paired labels, not new trials.
        return self.rows, self.receipt["rows"], 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--data", type=Path, default=HERE.parent/"data/prospective")
    p.add_argument("--case", required=True, help="frozen existing manifest case")
    p.add_argument("--out", type=Path, required=True, help="new directory")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt_file = args.data/"receipts"/f"{args.case}.json"
    receipt = json.loads(receipt_file.read_text())
    pair_file = args.data/"pairs.jsonl"
    rows = [json.loads(line) for line in pair_file.read_text().splitlines()]
    rows = [r for r in rows if r["case"] == args.case]
    collect.check(receipt["emitted_noops"] == 0 and len(rows) == receipt["selected"],
                  "this replay expects every original sampled index to be recorded")
    collect.check(len(rows) > 0 and len({r["split"] for r in rows}) == 1,
                  "missing or mixed-case pairs")
    reset = datetime.fromisoformat(receipt["actual_start"]).strftime("%Y-%m-%d %H:%M")
    collect.check(all(reset == r["reset_at"] for r in rows), "receipt reset mismatch")
    params = SimpleNamespace(
        repo=args.repo.resolve(), case=args.case, scenario=receipt["scenario"], start=reset,
        seed=receipt["seed"], split=rows[0]["split"], end_tick=receipt["end_tick"],
        spacing=receipt["spacing"], warm=receipt["warm"], probe_steps=receipt["probe_steps"],
        samples=receipt["max_samples"], safety_details=False, arm_timeout=1800,
    )
    sys.path.insert(0, str(params.repo))
    collect.check(snapshot(params.repo) == json.loads((args.data/"environment.json").read_text()),
                  "runtime environment differs from the original capture")
    collect.make_policies = save_instrumented_scores
    print("Rechecking original labels; no new paired actions are generated.")
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        replay = ScoreReplay(params, work, rows, receipt)
        collect.simulate(params, work, work, replay)
        replay_receipt = json.loads((work/"receipt.json").read_text())
        collect.check(replay_receipt["config_sha256"] == receipt["config_sha256"], "scenario config differs")
        collect.check(replay_receipt["versions"] == receipt["versions"], "runtime component versions differ")
    (args.out/"scores.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in replay.scores),encoding="utf-8")
    sha = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()
    proof = dict(case=args.case, scenario=receipt["scenario"], start=reset, seed=receipt["seed"],
                 notebook_sha256=receipt["notebook_sha256"], config_sha256=receipt["config_sha256"],
                 original_pair_file_sha256=sha(pair_file), original_case_receipt_sha256=sha(receipt_file),
                 components=list(collect.COMPONENTS), captured_pairs=len(replay.scores),
                 parent_ticks=receipt["end_tick"], reconstructed_overlapping_baseline_ticks=replay.comparison_ticks,
                 every_parent_action_matched_pristine_v68=True,
                 exact_features_and_incumbent_horizon_sums=True,
                 intervention="none; only original incumbent trajectory replayed",
                 versions=receipt["versions"])
    (args.out/"replay_receipt.json").write_text(json.dumps(proof, indent=2)+"\n")
    print(f"{len(replay.scores)} original scores, {replay.comparison_ticks} exact baseline window ticks")


if __name__ == "__main__":
    main()
