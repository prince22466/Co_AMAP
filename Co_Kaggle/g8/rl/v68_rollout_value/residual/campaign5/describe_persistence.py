"""Descriptive measurement only. Does not fit, calibrate or select a model."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HORIZONS = {"50m": ("10", "outcome_10"), "4h": ("48", "outcome_48"),
            "through_opening_to_fixed_end": ("opening", "next_opening")}

def joint(y):
    return y[0] < -1e-12 and y[1] < -1e-12 and y[2] <= 1e-12

def describe(data):
    rows = [json.loads(s) for s in (data / "pairs.jsonl").read_text().splitlines()]
    receipt = {p.stem: json.loads(p.read_text()) for p in (data / "receipts").glob("*.json")}
    index = {(case, x["state_id"], x["candidate_id"]): x for case, r in receipt.items() for x in r["rows"]}
    assert len(index) == len(rows)
    counts, records = defaultdict(Counter), []
    for row in rows:
        case, state, candidate = row["case"], row["state_id"], row["candidate_id"]
        item = index[case, state, candidate]
        group = row["label_source"] + "/" + row["selection_group"]
        measures = {}
        for horizon, (suffix, key) in HORIZONS.items():
            raw = item[key]
            if raw is None:
                continue
            y = row[f"adv_{suffix}"]
            is_joint = joint(y)
            is_material = is_joint and sum(y) <= -0.001
            count = counts[group, horizon]
            count.update(labels=1, total_lower=int(sum(y) < 0), joint=int(is_joint),
                         material_joint=int(is_material))
            measures[horizon] = dict(ticks=raw["n"], normalized_total_delta=sum(y),
                                      cumulative_weighted_loss_delta=sum(raw["delta"][:3]),
                                      cumulative_weighted_components_delta=raw["delta"][:3],
                                      electric_kwh_delta=raw["delta"][3], gas_kwh_delta=raw["delta"][4],
                                      joint=is_joint, material_joint=is_material)
        safety = {}
        for scope in ("full", "opening_first_hour"):
            inc, alt = (item["safety"][arm][scope] for arm in ("incumbent", "challenger"))
            if inc is None:
                assert alt is None
                continue
            safety[scope] = {k: alt[k] - inc[k] for k in (
                "cold_room_steps", "hot_room_steps", "worst_cold_K", "worst_hot_K")}
        records.append(dict(case=case, state=state, candidate_id=candidate, candidate=row["challenger"],
                            source=row["label_source"], group=row["selection_group"], horizons=measures,
                            occupied_room_safety_delta=safety))
    return dict(note="Separate first-action branches, not deployable policy or independent episodes. "
                     "Normalized deltas use horizon-specific incumbent total; cumulative weighted deltas "
                     "and kWh are separate. Opening includes the verified opening through next-day 10:05. "
                     "Material joint means both weighted resource components decrease, discomfort does "
                     "not increase, and normalized total falls by at least 0.1%.",
                component_order=["weighted_energy_cost", "weighted_carbon", "weighted_discomfort"],
                groups={g: {h: dict(counts[g, h]) for h in HORIZONS if (g, h) in counts}
                        for g in sorted({g for g, _ in counts})},
                rows=records)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    args = p.parse_args()
    print(json.dumps(describe(args.data), indent=2, allow_nan=False))
