"""Compare frozen learned action values and V68's original score on matched pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
# The project is intentionally runnable without a package install.
sys.path.insert(0, str(PROJECT))
from rollout_value import (EPS, HORIZONS, MATERIAL, estimate, joint, proposes,
                           read_rows, signature, supported, validate)

KEY = ("case", "layout", "weather", "date", "tick", "ahu", "incumbent", "challenger")
ARCHIVE_KEY = tuple(k for k in KEY if k != "ahu")
ALL_HORIZONS = (*HORIZONS, "opening")


def key(row, key_fields=KEY):
    return tuple(row[k] for k in key_fields)


def join_scores(rows, scores, key_fields=KEY):
    """Fail closed on missing, extra, duplicate or numerically mismatched pairs."""
    expected = {key(r, key_fields) for r in rows}
    by_key = {key(r, key_fields): r for r in scores}
    if len(expected) != len(rows) or len(by_key) != len(scores):
        raise ValueError("duplicate score or data key")
    if set(by_key) != expected:
        raise ValueError("original score replay must match every data key exactly")
    result = []
    for r in rows:
        s = by_key[key(r, key_fields)]
        if not np.array_equal(np.asarray(s["x"], dtype=float), np.asarray(r["x"], dtype=float)):
            raise ValueError(f"replayed decision features differ: {key(r, key_fields)}")
        for field in ("split", "reset_at"):
            if field in s and s[field] != r[field]:
                raise ValueError(f"replayed metadata differs: {field}")
        values = np.asarray([s["score_incumbent"], s["score_challenger"]], dtype=float)
        if not np.isfinite(values).all() or not np.isfinite(values[1]-values[0]):
            raise ValueError(f"nonfinite original score/delta: {key(r, key_fields)}")
        if ("score_challenger_minus_incumbent" in s and
                s["score_challenger_minus_incumbent"] != values[1]-values[0]):
            raise ValueError(f"replayed score delta differs: {key(r, key_fields)}")
        native = {k: s[k] for k in ("incumbent_index", "challenger_index", "raw_argmin_index",
                                    "fallback_to_reference", "horizon_ticks", "min_gain_frac",
                                    "score_reference_p10") if k in s}
        result.append(dict(r, score_incumbent=float(values[0]), score_challenger=float(values[1]),
                           native_selection=native))
    return result


def macro(rows, values):
    """Equal-case mean; overlapping intervention windows are not summed."""
    cases = sorted({r["case"] for r in rows})
    arr = np.asarray(values, dtype=float)
    return np.mean([arr[[r["case"] == c for r in rows]].mean(axis=0) for c in cases], axis=0)


def calibrate(development, horizon):
    """One nonnegative scale >=0, no intercept, fitted only on actual train returns."""
    if not development or any(r["split"] != "train" for r in development):
        raise ValueError("score calibration requires training rows only")
    d = np.array([r["score_challenger"]-r["score_incumbent"] for r in development])
    y = np.array([sum(r[f"adv_{horizon}"]) for r in development])
    # Positive slope preserves raw ordering; zero slope is degenerate/abstention.
    denom = float(macro(development, d*d))
    if denom == 0:
        return 0.
    slope = float(macro(development, d*y)/denom)
    if not np.isfinite(slope):
        raise ValueError("nonfinite scalar calibration")
    return max(0., slope)


def signs(values, atol=EPS):
    v = np.asarray(values, dtype=float)
    return np.where(v < -atol, -1, np.where(v > atol, 1, 0))


def choice_stats(rows, y, choose):
    """Return descriptive, realized matched-pair decision quality."""
    y = np.asarray(y, dtype=float)
    choose = np.asarray(choose, dtype=bool)
    t = y.sum(axis=1)
    g = np.array([joint(a) for a in y], dtype=bool)
    material = g & (t <= -MATERIAL)
    actual = np.where(choose[:, None], y, 0.)
    loss = actual.sum(axis=1)
    regret = loss-np.minimum(0., t)
    comfort_regression = choose & (y[:, 2] > EPS)
    return {
        "challengers_chosen": int(choose.sum()),
        "correct_min_loss_choices": int((regret <= EPS).sum()),
        "total_loss_improvements": int((choose & (t < -EPS)).sum()),
        "total_loss_regressions": int((choose & (t > EPS)).sum()),
        "discomfort_regressions": int(comfort_regression.sum()),
        "joint_improvements": int((choose & g).sum()),
        "material_joint_improvements": int((choose & material).sum()),
        "macro_mean_realized_component_change_vs_v68": macro(rows, actual).tolist(),
        "macro_mean_realized_total_change_vs_v68": float(macro(rows, loss)),
        "macro_mean_regret_vs_unconstrained_two_action_oracle": float(macro(rows, regret)),
    }


def evaluate(rows, model, horizon, slope, save_rows=False, key_fields=KEY):
    """Same true horizon and arms for every ranking rule."""
    y = np.array([r[f"adv_{horizon}"] for r in rows])
    t = y.sum(axis=1)
    d = np.array([r["score_challenger"]-r["score_incumbent"] for r in rows])
    p = np.stack([estimate(model, r["x"], r["incumbent"], horizon) for r in rows])
    s = p.sum(axis=1)
    g = np.array([joint(a) for a in y], dtype=bool)
    material = g & (t <= -MATERIAL)
    support = np.array([supported(model, r["x"], r["incumbent"]) for r in rows])
    gate = np.array([proposes(model, r["x"], r["incumbent"], r["challenger"],
                             feasible=True, normal_cooling=r["load"] == "cool-only",
                             horizon=horizon) for r in rows])
    decisions = {
        "emitted_v68": np.zeros(len(rows), dtype=bool),
        "raw_original_score_rank": d < 0.,
        "learned_total_rank_ungated": s < -EPS,
        "learned_existing_joint_gate": gate,
        "unconstrained_two_action_oracle": t < -EPS,
        "material_joint_two_action_oracle": material,
    }
    out = {
        "eligible_pairs": len(rows),
        "true_challenger_lower_total": int((t < -EPS).sum()),
        "true_equal_total": int((abs(t) <= EPS).sum()),
        "true_joint_opportunities": int(g.sum()),
        "true_material_joint_opportunities": int(material.sum()),
        "learned_in_support": int(support.sum()),
        "total_advantage_mae": {
            "zero": float(macro(rows, abs(t))),
            "original_scalar_train_calibrated": float(macro(rows, abs(slope*d-t))),
            "learned_total": float(macro(rows, abs(s-t))),
        },
        "component_advantage_mae": {
            "zero": macro(rows, abs(y)).tolist(),
            "learned": macro(rows, abs(p-y)).tolist(),
            "original": "unavailable: native score is a scalar, not three measured components",
        },
        "strict_three_way_sign_agreement": {
            "zero_advantage": int((signs(t) == 0).sum()),
            "original_raw_score": int((signs(d, 0.) == signs(t)).sum()),
            "learned_total": int((signs(s) == signs(t)).sum()),
        },
        "decisions": {name: choice_stats(rows, y, choose) for name, choose in decisions.items()},
    }
    if save_rows:
        out["paired_predictions"] = [
            {**{k: r[k] for k in key_fields},
             "score_incumbent": r["score_incumbent"], "score_challenger": r["score_challenger"],
             "original_raw_delta": float(d[i]), "original_calibrated_delta": float(slope*d[i]),
             "measured_components": y[i].tolist(), "measured_total": float(t[i]),
             "learned_components": p[i].tolist(), "learned_total": float(s[i]),
             "learned_in_support": bool(support[i]),
             "native_selection": r["native_selection"],
             "choose_challenger": {name: bool(m[i]) for name, m in decisions.items()}}
            for i, r in enumerate(rows)]
    return out


def selection_summary(rows, allow_missing_global=False):
    metadata = [r["native_selection"] for r in rows]
    if not all("horizon_ticks" in m and "incumbent_index" in m for m in metadata):
        raise ValueError("missing native horizon or incumbent metadata")
    has_global = all(set(("raw_argmin_index", "fallback_to_reference")) <= set(m)
                     for m in metadata)
    if not has_global and not allow_missing_global:
        raise ValueError("missing native selection metadata")
    return {
        "n": len(rows),
        "native_horizon_ticks": sorted({m["horizon_ticks"] for m in metadata}),
        "raw_global_argmin_different_from_emitted": (sum(
            m["raw_argmin_index"] != m["incumbent_index"] for m in metadata)
            if has_global else "not captured in archive reconstruction"),
        "reference_fallbacks": (sum(bool(m["fallback_to_reference"]) for m in metadata)
                                if has_global else "not captured in archive reconstruction"),
        "challenger_lower_raw_score": sum(r["score_challenger"] < r["score_incumbent"] for r in rows),
    }


def compare(data_path, scores_path, model_path, out, panel="prospective"):
    rows = read_rows(data_path)
    if panel == "prospective":
        development, holdout = validate(rows, known_layout_cases=["ks1"])
        if (len(development), len(holdout)) != (9, 8) or not all("adv_opening" in r for r in rows):
            raise ValueError("expected complete 17-pair prospective panel with opening outcomes")
        key_fields, horizons = KEY, ALL_HORIZONS
        evidence = ("prospective exact feature/template and measured incumbent-outcomes replay; "
                    "previously inspected, not blind")
    elif panel == "archive":
        development, holdout = validate(rows)
        if (len(development), len(holdout)) != (32, 32) or any("adv_opening" in r for r in rows):
            raise ValueError("expected complete 64-pair short-horizon historical archive")
        key_fields, horizons = ARCHIVE_KEY, HORIZONS
        evidence = ("historical proxy score reconstruction; exact archived feature/template/tick matches; "
                    "four preserved five-component long baseline sums matched; original raw costs, "
                    "AHU IDs, and other absolute baseline receipts unavailable; previously examined holdout")
    else:
        raise ValueError("unknown panel")
    model = json.loads(Path(model_path).read_text())
    if model["train_sha256"] != signature(development):
        raise ValueError("learned artifact does not match the panel's original training split")
    joined = join_scores(rows, read_rows(scores_path), key_fields)
    development = [r for r in joined if r["split"] == "train"]
    holdout = [r for r in joined if r["split"] == "holdout"]
    report = {
        "panel": panel, "evidence_grade": evidence,
        "train_pairs": len(development), "holdout_pairs": len(holdout),
        "training_cases": sorted({r["case"] for r in development}),
        "evaluation_cases": sorted({r["case"] for r in holdout}),
        "source_sha256": {name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                          for name, p in (("data", data_path), ("original_scores", scores_path),
                                          ("frozen_model", model_path))},
        "scope": "paired single first-action cooling alternatives, same V68 continuation; not full policy",
        "original_native_score_selection": {"training": selection_summary(development, panel == "archive"),
                                            "holdout": selection_summary(holdout, panel == "archive")},
        "calibration": "per horizon, nonnegative scale through origin fitted by case-balanced train MSE only",
        "score_units": "normalized paired loss = challenger minus V68 incumbent / incumbent total measured window loss",
        "horizons": {},
        "paired_8640_step_policy": "not evaluated",
        "promotion": "not accepted",
    }
    for h in horizons:
        slope = calibrate(development, h)
        entry = evaluate(holdout, model, h, slope, save_rows=True, key_fields=key_fields)
        entry["calibration_scale"] = slope
        entry["by_case"] = {c: evaluate([r for r in holdout if r["case"] == c], model, h, slope, key_fields=key_fields)
                            for c in report["evaluation_cases"]}
        report["horizons"][str(h)] = entry
    Path(out).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=("prospective", "archive"), default="prospective")
    p.add_argument("--data", type=Path)
    p.add_argument("--scores", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.panel == "prospective":
        data, folder, model = PROJECT/"data/prospective/pairs.jsonl", HERE, PROJECT/"results/prospective/model.json"
    else:
        data, folder, model = PROJECT/"data/pairs.jsonl", HERE/"archive", PROJECT/"results/model.json"
    res = compare(args.data or data, args.scores or folder/"original_scores.jsonl",
                  args.model or model, args.out or folder/"report.json", args.panel)
    for h, row in res["horizons"].items():
        print(f"{h}: MAE {row['total_advantage_mae']}; strict sign matches "
              f"{row['strict_three_way_sign_agreement']}; "
              f"oracle material wins {row['true_material_joint_opportunities']}; "
              f"gated switches {row['decisions']['learned_existing_joint_gate']['challengers_chosen']}")
