"""Fit offline, freeze the artifact, and score distinct scenario groups with audited layout and weather-strip splits."""
import argparse
import json
from pathlib import Path
import numpy as np
from rollout_value import (EPS, HORIZONS, MATERIAL, estimate, fit, joint,
                           proposes, read_rows, supported, validate)

HERE = Path(__file__).resolve().parent


def evaluate(model, rows, decision_horizon=48):
    cases = sorted({r["case"] for r in rows})
    groups = [np.array([r["case"] == c for r in rows]) for c in cases]
    def case_mean(values):
        return np.mean([values[grp].mean(axis=0) for grp in groups], axis=0)

    metrics = {}
    for h in (*HORIZONS, "opening"):
        if str(h) not in model["heads"] or not all(f"adv_{h}" in r for r in rows):
            continue
        y = np.array([r[f"adv_{h}"] for r in rows])
        p = np.stack([estimate(model, r["x"], r["incumbent"], h) for r in rows])
        metrics[str(h)] = {
            "critic_mae": case_mean(abs(p-y)).tolist(),
            "unchanged_mae": case_mean(abs(y)).tolist(),
            "train_mean_mae": case_mean(abs(model["heads"][str(h)]["offset"] - y)).tolist(),
        }
    true = np.array([r[f"adv_{decision_horizon}"] for r in rows])
    proposal = np.array([proposes(model, r["x"], r["incumbent"], r["challenger"],
                                  feasible=True, normal_cooling=r["load"] == "cool-only", horizon=decision_horizon)
                         for r in rows])
    good = np.array([joint(y) for y in true])
    material = good & (true.sum(axis=1) <= -MATERIAL)
    policy_delta = np.where(proposal[:, None], true, 0)
    # These are descriptive ONE-INTERVENTION window means, not policy episodes.
    summary = {"eligible_pairs": len(rows),
               "support": sum(supported(model, r["x"], r["incumbent"]) for r in rows),
               "proposed": int(proposal.sum()),
               "actually_joint": int((proposal & good).sum()),
               "actually_material_joint": int((proposal & material).sum()),
               "material_joint_layouts": sorted({r["layout"] for r, won in zip(rows, proposal & material) if won}),
               "available_joint": int(good.sum()),
               "available_material_joint": int(material.sum()),
               "best_available_joint_saving": float(-true[good].sum(axis=1).min()) if good.any() else None,
               "mean_single_intervention_change": case_mean(policy_delta).tolist(),
               "by_case": {
                   c: {"n": int(g.sum()), "proposed": int(proposal[g].sum()),
                       "actual_joint": int((proposal[g] & good[g]).sum()),
                       "opportunities": int(material[g].sum())}
                   for c,g in zip(cases, groups)}}
    return {"macro_mae_by_horizon": metrics, "shadow_vs_v68": summary}


def cohort_groups(train, test):
    layouts = {r["layout"] for r in train}
    cities = {r["weather"].rsplit("_", 1)[0] for r in train}
    return {f"{layout}_layout__{city}_city": [
        r for r in test if (r["layout"] in layouts) == (layout == "known")
        and (r["weather"].rsplit("_", 1)[0] in cities) == (city == "known")]
        for layout in ("known", "unseen") for city in ("known", "unseen")}


def offline_checks(evaluation, horizon, training_layouts):
    mae = evaluation["macro_mae_by_horizon"][str(horizon)]
    sh = evaluation["shadow_vs_v68"]
    unseen_winning_layouts = set(sh["material_joint_layouts"]) - set(training_layouts)
    return {
        "decision_horizon_mae_better_than_zero_on_each_component":
            all(v < z for v, z in zip(mae["critic_mae"], mae["unchanged_mae"])),
        "all_proposals_joint_and_material":
            sh["proposed"] > 0 and sh["actually_material_joint"] == sh["proposed"],
        "benefit_on_at_least_two_unseen_layouts": len(unseen_winning_layouts) >= 2,
    }


def train(data, out, known_layout_cases=()):
    development, holdout = validate(read_rows(data), known_layout_cases)
    model = fit(development)
    out.mkdir(parents=True, exist_ok=True)
    (out/"model.json").write_text(json.dumps(model, indent=2, allow_nan=False)+"\n")
    model = json.loads((out/"model.json").read_text())
    has_opening = ("opening" in model["heads"] and all("adv_opening" in r for r in holdout))
    horizon = "opening" if has_opening else 48
    ev = evaluate(model, holdout, horizon)
    # The known-layout evaluation is deliberately separate from transfer to unseen layouts.
    cohorts = {k: (evaluate(model,v,horizon) if v else {"eligible_pairs": 0, "status": "not evaluated"})
               for k,v in cohort_groups(development,holdout).items()}
    offline = offline_checks(ev, horizon, {r["layout"] for r in development})
    result = {"method": "fixed alpha=10 weighted multi-output ridge; offline paired action advantages",
              "train_pairs": len(development), "holdout_pairs": len(holdout),
              "train_cases": sorted({r["case"] for r in development}),
              "holdout_cases": sorted({r["case"] for r in holdout}), **ev,
              "decision_horizon": horizon, "heldout_cohorts": cohorts,
              "verified_opening_labels": {"in_train": sum("adv_opening" in r for r in development),
                  "in_holdout": sum("adv_opening" in r for r in holdout)},
              "acceptance": {"offline_checks": offline, "offline_pass": all(offline.values()),
                             "new_next_opening_panel": "exploratory only" if has_opening else "not evaluated",
                             "paired_8640_step_policy": "not evaluated",
                             "promotion": "not accepted"}}
    (out/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE/"data/pairs.jsonl")
    p.add_argument("--out", type=Path, default=HERE/"results")
    p.add_argument("--known-layout-case", action="append", default=[],
                   help="explicitly designated holdout with a training layout and disjoint weather-strip ID (repeatable)")
    a = p.parse_args()
    res = train(a.data, a.out, a.known_layout_case)
    print(f"Trained on {res['train_pairs']} pairs. Evaluated {res['holdout_pairs']} other pairs.")
    print("Holdout:", json.dumps(res["shadow_vs_v68"], sort_keys=True))
    print("Acceptance:", json.dumps(res["acceptance"], sort_keys=True))
