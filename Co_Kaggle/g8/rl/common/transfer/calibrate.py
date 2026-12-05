"""Fit bounded scenario weights on V33–V36 and evaluate later frozen submissions."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ..evaluation import save_json


def calibrate(report):
    public = {int(v): r["public"] for v, r in report["summary"]["combined"].items()}
    training = [34, 35, 36]
    rows = report["episodes"]
    scenarios = sorted({row["scenario"] for row in rows})
    losses = {(r["version"], r["scenario"]): r["loss"] for r in rows}
    if len(losses) != len(rows):
        raise ValueError("Duplicate policy/scenario result")

    def change(version):
        return np.array([losses[version, s] - losses[33, s] for s in scenarios])

    count = len(scenarios)
    uniform = np.full(count, 1 / count)
    # Express errors in units of 0.001 public loss for numerical conditioning.
    x = np.stack([change(v) for v in training]) / 0.001
    y = np.array([public[v] - public[33] for v in training]) / 0.001

    def objective(w):
        residual = x @ w - y
        shift = w - uniform
        return residual @ residual + count * (shift @ shift)

    fit = minimize(
        objective,
        uniform,
        jac=lambda w: 2 * (x.T @ (x @ w - y) + count * (w - uniform)),
        method="SLSQP",
        bounds=[(0.25 / count, 2 / count)] * count,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    estimates = {v: float(public[33] + change(v) @ fit.x) for v in sorted(public)}
    return {
        "panel_sha256": report["panel_sha256"],
        "anchor": 33,
        "fit_versions": training,
        "weights": dict(zip(scenarios, fit.x.tolist())),
        "effective_case_count": float(1 / (fit.x @ fit.x)),
        "estimates": estimates,
        "errors": {
            v: score - public[v] if public[v] is not None else None
            for v, score in estimates.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    save_json(args.out, calibrate(json.loads(args.historical.read_text())))
