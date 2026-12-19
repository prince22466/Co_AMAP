"""Fit on B1/B4 only and score independent B2/B7 P23 development traces."""
import argparse
from dataclasses import astuple
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

from .staged_forecast import PRIOR, RecoveryParameters, forecast_trajectory

DONORS = ("building_train_1/fairbanks_1", "building_train_4/fairbanks_4")
VALIDATION = ("building_train_2/fairbanks_2", "building_train_7/fairbanks_7")
BOUNDS = ((0.025, 0.15, 0.0, 0.7, 1.5, 1.0, 0.0),
          (0.25, 1.4, 0.03, 1.7, 12.0, 12.0, 0.08))
LOW = 294.0


def clock_samples(path, case, *, starts):
    """Use geometry/weather and lagged room measurements at a fixed clock origin."""
    with np.load(path, allow_pickle=False) as archive:
        m = json.loads(str(archive["metadata"]))
        if m["row"]["scenario"] != case or m["seeds"]["occupancy"] != 184271:
            raise ValueError(f"{path}: unexpected scenario or dev seed")
        prior, out, post = archive["pre"], archive["outside"], archive["post"]
    area = np.asarray(m["room_area"], dtype=float)
    ids = m["vav_ids"]
    assert area.shape == (len(ids),) and prior.shape == post.shape
    samples = []
    for warmup in starts:
        for idle in (4, 3, 2, 1):
            t = warmup - idle
            # At decision t, VAV temperature still corresponds to pre[t-1].
            now = prior[t-1]
            drift = np.clip((now - prior[t-5])/4.0, -0.35, 0.05)
            samples.append(
                dict(origin=t, current=now, outdoor=out[t], area=area, drift=drift, idle=idle,
                     labels=post[warmup:warmup+12], ids=ids)
            )
    return samples, {
        "scenario": case, "seed": m["seeds"]["occupancy"],
        "convection_seed": m["seeds"]["convection"], "steps": m["row"]["steps"],
        "config_sha256": m["config_sha256"], "trace_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def predict(sample, vector):
    return forecast_trajectory(
        sample["current"], sample["outdoor"], idle_steps=sample["idle"], room_area_cells=sample["area"],
        idle_drift_k_per_step=sample["drift"], floor_k=LOW, parameters=RecoveryParameters(*vector),
    )


def fit(groups):
    initial = np.asarray(astuple(PRIOR))
    loss_scales = np.array([0.06, 0.5, 0.01, 0.35, 3.0, 2.5, 0.025])

    def residuals(p):
        errors = []
        for items in groups:
            samples = []
            for s in items:
                chilly = s["current"] < LOW
                p_s = predict(s, p)[:, chilly]
                residual = p_s - s["labels"][:, chilly]
                # Prioritize the arrival deadline without ignoring early overshoot.
                residual[-1] *= 2.0
                samples.append(residual.ravel())
            e = np.concatenate(samples)
            if not len(e):
                raise ValueError("donor has no cold rooms at any origin")
            errors.append(e / np.sqrt(len(e)))
        errors.append(0.10 * (p-initial) / loss_scales)
        return np.concatenate(errors)

    result = least_squares(residuals, initial, bounds=BOUNDS, max_nfev=170)
    if not result.success:
        raise RuntimeError(f"fit did not converge: {result.message}")
    return result.x


def metrics(values, label, mask):
    errors = values[mask] - label[mask]
    return {
        "coverage": float(np.mean(errors <= 0.0)),
        "mae_k": float(np.mean(np.abs(errors))),
        "mean_bias_k": float(np.mean(errors)),
        "rmse_k": float(np.sqrt(np.mean(errors**2))),
        "p95_overprediction_k": float(np.quantile(errors, .95)),
    }


def detection(values, label, threshold):
    flagged = values < threshold
    actual = label < threshold
    count, positives = int(np.sum(flagged)), int(np.sum(actual))
    tp = int(np.sum(flagged & actual))
    return dict(flagged=count, actual=positives, true_positive=tp, false_positive=count-tp,
                precision=tp/count if count else None, recall=tp/positives if positives else None)


def top_k(sample, values, n=2):
    ix = np.argsort(values, kind="stable")[:n]
    return [
        {"room": sample["ids"][i], "actual_finish_k": float(sample["labels"][-1, i])}
        for i in ix
    ]


def _rho(values, target):
    value = float(spearmanr(values, target).statistic)
    return value if np.isfinite(value) else None


def evaluate(sample, vector, margin):
    point = predict(sample, vector)[-1]
    obs, actual = sample["current"], sample["labels"][-1]
    bound = point - margin
    cold = obs < LOW
    burden = sample["area"] * np.maximum(0.0, LOW-obs)
    return {
        "origin_zero_based": sample["origin"], "idle_steps": sample["idle"],
        "room_count": len(point), "initial_outdoor_k": float(sample["outdoor"]),
        "actual_min_k": float(actual.min()), "actual_median_k": float(np.median(actual)),
        "predicted_min_k": float(point.min()), "predicted_median_k": float(np.median(point)),
        "point": metrics(point, actual, np.ones_like(cold)),
        "cold_at_origin_point": metrics(point, actual, cold),
        "lower": metrics(bound, actual, np.ones_like(cold)),
        "detection": {str(t): {"point": detection(point, actual, t), "lower": detection(bound, actual, t)}
                      for t in (292.0, 294.0)},
        "rank_spearman": {
            "staged_model": _rho(point, actual), "initial_temperature": _rho(obs, actual),
            "area_x_deficit": _rho(-burden, actual),
        },
        "top_two": {
            "staged_model": top_k(sample, point), "initial_temperature": top_k(sample, obs),
            "area_x_deficit": top_k(sample, -burden), "ground_truth": top_k(sample, actual),
        },
    }


def run(donor_paths, validation_paths, output):
    # The independent validation inputs are not loaded until fit and lower
    # confidence margin are locked. Never mix them into the training groups.
    donor = [clock_samples(p, c, starts=(276, 564)) for p, c in zip(donor_paths, DONORS, strict=True)]
    donor_data, donor_info = zip(*donor, strict=True)
    coef = fit(donor_data)
    loo_buffers = []
    for train, excluded in ((0, 1), (1, 0)):
        p = fit([donor_data[train]])
        err = [
            (predict(s, p)[-1] - s["labels"][-1])[s["current"] < LOW]
            for s in donor_data[excluded]
        ]
        loo_buffers.append(float(np.quantile(np.concatenate(err), .90)))
    margin = max(0.0, *loo_buffers)
    val_rows = []
    for case, p in zip(VALIDATION, validation_paths, strict=True):
        samples, info = clock_samples(p, case, starts=(276,))
        val_rows.append({**info, "origins": [evaluate(s, coef, margin) for s in samples]})
    receipt = {
        "stage_count": 12,
        "forecast": "P23 nominal arrival prediction, not counterfactual earlier commands",
        "model_input": ["one-tick-lagged room temperature", "present outdoor temperature",
                        "past 4-step temperature drift", "visible zone-map area", "known schedule"],
        "fitted_parameters": RecoveryParameters(*map(float, coef)).__dict__,
        "leave_one_building_out_donor_90pct_overprediction_k": loo_buffers,
        "lower_margin_k": margin,
        "fit_donors": donor_info, "independent_development_validation": val_rows,
        "notes": "Two development donors only; leave-building-out calibration is descriptive, not coverage guarantee. "
                 "The same room across early origins is not an independent trial. "
                 "B2/B7 validation predicts baseline trajectories only; it proves no closed-loop or energy benefit.",
    }
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donors", nargs=2, type=Path, required=True, metavar=("B1", "B4"))
    parser.add_argument("--validation", nargs=2, type=Path, required=True, metavar=("B2", "B7"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.donors, args.validation, args.out)


if __name__ == "__main__":
    main()
