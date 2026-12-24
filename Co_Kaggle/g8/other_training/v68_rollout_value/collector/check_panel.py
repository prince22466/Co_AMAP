"""Cross-check prospective row/receipt joins, labels, and paired windows using stdlib."""
import argparse
from datetime import datetime, timedelta
import json
from math import isclose, isfinite
from pathlib import Path

from run_panel import read_manifest


def verify(panel, manifest=None):
    rows = [json.loads(line) for line in (panel / "pairs.jsonl").read_text().splitlines()]
    result, known = {}, set()
    for case in (read_manifest(manifest) if manifest else read_manifest()):
        name = case["case"]
        path = panel / "receipts" / f"{name}.json"
        if not path.exists():
            path = panel / name / "receipt.json"
        rec = json.loads(path.read_text())
        scoped = [row for row in rows if row["case"] == name]
        check = lambda x, msg: _require(x, name + ": " + msg)
        check(rec["pairs"] == len(scoped) == len(rec["rows"]), "row count or receipt mismatch")
        check(rec["selected"] == rec["emitted_noops"] + len(scoped), "missing sampled alternative")
        check(rec["scenario"] == case["scenario"], "scenario mismatch")
        check(datetime.fromisoformat(rec["actual_start"]) == datetime.fromisoformat(case["start"]),
              "reset clock differs from manifest")
        check(rec["seed"] == int(case["seed"]) and rec["max_samples"] == int(case["samples"]),
              "seed or quota differs from manifest")
        result[name] = dict(pairs=len(scoped), opening=0, matched_noop_ticks=0)
        for row, receipt in zip(scoped, rec["rows"]):
            key = (name, row["tick"], row["ahu"])
            check(key not in known, "duplicate intervention")
            known.add(key)
            check(row["split"] == case["split"] and row["reset_at"] == case["start"]
                  and row["layout"] + "/" + row["weather"] == case["scenario"], "case metadata drift")
            check(row["tick"] == receipt["tick"] and row["ahu"] == receipt["ahu"], "intervention mismatch")
            check(receipt["matched_noop_steps"] == rec["end_tick"] - row["tick"], "truncated/noop mismatch")
            result[name]["matched_noop_ticks"] += receipt["matched_noop_steps"]
            check(len(row["x"]) == 7 and all(isfinite(v) and abs(v)<=8 for v in row["x"]), "features invalid")
            outcomes = [("adv_10", "outcome_10", 10), ("adv_48", "outcome_48", 48)]
            if receipt["next_opening"] is not None:
                result[name]["opening"] += 1
                n, k = row["opening_n_steps"], row["opening_tick"]
                window = receipt["next_opening"]
                start = datetime.fromisoformat(receipt["actual_intervention_end"])
                end = datetime.fromisoformat(receipt["actual_followthrough_end"])
                opening_time = datetime.fromisoformat(window["opening_tick_end"])
                check(opening_time == start + timedelta(minutes=5*k) and opening_time.date() > start.date(),
                      "opening offset or date mismatch")
                check(n == receipt["matched_noop_steps"] and n >= k+12 and
                      end == start + timedelta(minutes=5*(n-1)), "incomplete reopening follow-through")
                outcomes.append(("adv_opening", "next_opening", n))
            else:
                check("adv_opening" not in row, "unknown opening leaked into target")
            for target, label, n in outcomes:
                out = receipt[label]
                a, b = out["challenger"], out["incumbent"]
                check(len(a) == len(b) == len(out["delta"]) == 7 and out["n"] == n, "component shape mismatch")
                check(tuple(receipt["components"]) == ("energy","carbon","comfort","electric_kwh","gas_kwh","cold","hot"),
                      "component order mismatch")
                den = sum(b[:3])
                check(den > 1e-12 and isclose(den, out["relative_to_incumbent_total"], rel_tol=1e-12), "bad denominator")
                check(all(isclose(x-y,z, rel_tol=1e-11, abs_tol=1e-14)
                          for x,y,z in zip(a,b,out["delta"])), "raw differences do not reconcile")
                values = row[target]
                check(len(values)==3 and all(isclose((x-y)/den, z, rel_tol=1e-11, abs_tol=1e-14)
                          for x,y,z in zip(a[:3],b[:3],values)), "loss target does not reconcile")
        check(len(scoped) <= int(case["samples"]), "over quota")
    _require(len(known) == len(rows), "unassigned rows")
    return result


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("--manifest", type=Path, help="predeclared TSV (defaults to the bundled panel)")
    args = p.parse_args()
    print(json.dumps(verify(args.panel, args.manifest), indent=2))
