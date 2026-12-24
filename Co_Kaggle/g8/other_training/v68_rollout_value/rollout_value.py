"""Offline estimate of a single cooling intervention's advantage over V68.

No simulator import, candidate construction or action mutation, and no use of
future observations. The output is a relative paired loss, NOT V68's raw score.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

FEATURES = ("outdoor_scaled", "hot_margin_scaled", "free_drift_scaled",
            "cooling_demand_scaled", "requested_sat_delta_scaled",
            "delivered_sat_delta_scaled", "log_flow_ratio_scaled")
COMPONENTS = ("weighted_energy_cost", "weighted_carbon", "weighted_discomfort")
HORIZONS = (10, 48)
MATERIAL = .001
EPS = 1e-12


def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows


def signature(rows):
    # All rows in canonical order as used for training, never holdout labels.
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def design(x, incumbent):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (len(FEATURES),) or not np.isfinite(v).all() or np.max(abs(v)) > 8:
        raise ValueError("expected seven finite, capture-scaled features within [-8, 8]")
    return np.append(v, float(incumbent.startswith("sat_")))


def weather_interval(row):
    """Bound the weather exposure from reset through the latest labeled step."""
    day = datetime.strptime(row["date"], "%Y-%m-%d")
    if "reset_at" in row:
        start = datetime.strptime(row["reset_at"], "%Y-%m-%d %H:%M")
        if start.date() != day.date():
            raise ValueError("reset_at does not match reset date")
        latest_reset = start
    else:
        # The historical archive contains dates, not times. Allow any reset
        # time that day, even when this conservatism rejects a possible split.
        start = day
        latest_reset = day + timedelta(days=1)
    if type(row["tick"]) is not int or row["tick"] < 0:
        raise ValueError("expected nonnegative five-minute intervention tick")
    # Include the simulator's end-of-step timestamp, which can be one
    # five-minute tick beyond the nominal count relative to reset.
    end = latest_reset + timedelta(minutes=5 * (
        row["tick"] + max(48, row.get("opening_n_steps", 48)) + 1))
    return start, end


def validate(rows, known_layout_cases=()):
    if not rows:
        raise ValueError("empty dataset")
    seen = set()
    for r in rows:
        key = (r["layout"], r["weather"], r["date"], r["tick"])
        if key in seen:
            raise ValueError(f"duplicate intervention: {key}")
        seen.add(key)
        if r["load"] != "cool-only" or not r["challenger"].startswith("sat_"):
            raise ValueError("training data outside supported action family")
        design(r["x"], r["incumbent"])
        if r["split"] not in ("train", "holdout"):
            raise ValueError("unknown split")
        horizons = HORIZONS
        if "adv_opening" in r:
            if (not isinstance(r.get("opening_tick"), int) or
                not isinstance(r.get("opening_n_steps"), int) or r["opening_tick"] < 12 or
                r["opening_n_steps"] < max(48, r["opening_tick"] + 12)):
                raise ValueError("unverified opening horizon")
            horizons = (*horizons, "opening")
        for h in horizons:
            y = np.asarray(r[f"adv_{h}"], dtype=float)
            if y.shape != (3,) or not np.isfinite(y).all():
                raise ValueError(f"bad {h}-step label")
    train = [r for r in rows if r["split"] == "train"]
    hold = [r for r in rows if r["split"] == "holdout"]
    if not train or not hold:
        raise ValueError("train and holdout are required")
    for field in ("case", "weather"):
        overlap = {r[field] for r in train} & {r[field] for r in hold}
        if overlap:
            raise ValueError(f"split leakage in {field}: {sorted(overlap)}")
    # Different strips can be taken from the same city's hourly CSV. Refuse
    # overlapping realized weather intervals, conservatively including reset.
    intervals = {}
    for split_rows in (train, hold):
        for r in split_rows:
            city = r["weather"].rsplit("_", 1)[0]
            key = (r["split"], city, r["case"])
            start, end = weather_interval(r)
            if key in intervals:
                start = min(start, intervals[key][0])
                end = max(end, intervals[key][1])
            intervals[key] = (start, end)
    for (split, city, case), (start, end) in intervals.items():
        if split != "train":
            continue
        for (hsplit, hcity, hcase), (hstart, hend) in intervals.items():
            if hsplit == "holdout" and city == hcity and start <= hend and hstart <= end:
                raise ValueError(f"weather time split leakage: {case}, {hcase}")
    known = {r["layout"] for r in train}
    actual = {r["case"] for r in hold if r["layout"] in known}
    if set(known_layout_cases) != actual:
        raise ValueError("layout split leakage or misassigned known-layout cases: " + str(sorted(actual)))
    return train, hold


def fit(rows, alpha=10.):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("fit requires nonempty training rows only")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("positive ridge penalty required")
    X = np.stack([design(r["x"], r["incumbent"]) for r in rows])
    counts = {k: sum(r["case"] == k for r in rows) for k in {r["case"] for r in rows}}
    weights = np.array([len(rows)/(len(counts)*counts[r["case"]]) for r in rows])
    mu = np.average(X, axis=0, weights=weights)
    scale = np.sqrt(np.average((X-mu)**2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1.
    Z = (X-mu)/scale
    mat = Z.T @ (weights[:, None]*Z) + alpha*np.eye(Z.shape[1])
    heads = {}
    horizons = (*HORIZONS, "opening") if all("adv_opening" in r for r in rows) else HORIZONS
    for h in horizons:
        Y = np.array([r[f"adv_{h}"] for r in rows], dtype=float)
        offset = np.average(Y, axis=0, weights=weights)
        coef = np.linalg.solve(mat, Z.T @ (weights[:, None]*(Y-offset)))
        heads[str(h)] = {"offset": offset.tolist(), "coef": coef.tolist()}
    # Nearest analogues use only decision-time features and training layout,
    # never outcomes. This support check is not a calibrated safety bound.
    support = [{"x": r["x"], "grid": r["incumbent"].startswith("sat_"),
                "layout": r["layout"]} for r in rows]
    return {"schema": 1, "features": [*FEATURES, "incumbent_is_sat_grid"],
            "targets": list(COMPONENTS), "alpha": alpha, "mean": mu.tolist(),
            "scale": scale.tolist(), "heads": heads, "support": support,
            "train_sha256": signature(rows)}


def estimate(model, x, incumbent, horizon=48):
    if str(horizon) not in model["heads"]:
        raise ValueError("no trained model for this horizon")
    d = design(x, incumbent)
    head = model["heads"][str(horizon)]
    z = (d - model["mean"])/model["scale"]
    return z @ np.asarray(head["coef"]) + head["offset"]


def supported(model, x, incumbent):
    d = design(x, incumbent)
    near = [r["layout"] for r in model["support"] if r["grid"] == bool(d[-1])
            and np.sign(r["x"][4]) == np.sign(d[4])
            and np.sqrt(np.mean((d[:-1] - r["x"])**2)) <= 1.4]
    return len(near) >= 3 and len(set(near)) >= 2


def joint(y):
    return y[0] < -EPS and y[1] < -EPS and y[2] <= EPS


def proposes(model, x, incumbent, challenger, *, feasible, normal_cooling, horizon=48):
    """Shadow decision only; callers supply the original feasibility/context checks."""
    if (not feasible or not normal_cooling or not isinstance(incumbent, str)
            or not isinstance(challenger, str) or not challenger.startswith("sat_") or challenger == incumbent):
        return False
    try:
        if not supported(model, x, incumbent):
            return False
        p = estimate(model, x, incumbent, horizon)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(p).all() and joint(p) and p.sum() <= -MATERIAL)
