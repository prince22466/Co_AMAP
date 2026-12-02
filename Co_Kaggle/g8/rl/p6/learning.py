"""Fit a P5 residual policy update from logged antithetic simulator returns."""
import numpy as np

from ..common.evaluation import comparison
from ..p5.model import ResidualActor


def fit_actor(pilot, history, train_cases):
    directions, returns = [], []
    sigma = history["config"]["sigma"]
    for update in history["updates"]:
        for pair in update["perturbations"]:
            comparison(pair["minus"], pair["plus"])
            delta = []
            for plus, minus in zip(pair["plus"], pair["minus"], strict=True):
                if plus["scenario"] not in train_cases:
                    raise ValueError("Non-training return in gradient estimation")
                # Relative differences prevent a high-loss building from
                # dominating. The floor bounds sensitivity on cheap episodes.
                scale = max(.01, (plus["mean_loss"] + minus["mean_loss"]) / 2)
                delta.append((plus["mean_loss"] - minus["mean_loss"]) / scale)
            directions.append(pair["direction"])
            returns.append(np.mean(delta) / (2 * sigma))
    design = np.asarray(directions)
    # Share a slope across historical perturbation centers. Ridge regularizes
    # weak directions and the trust radius limits extrapolation at the pilot.
    gram = design.T @ design + len(design) * .1 * np.eye(len(pilot.weights))
    slope = np.linalg.solve(gram, design.T @ returns)
    step = -.35 * slope / max(.05, np.linalg.norm(slope))
    return ResidualActor(tuple(np.asarray(pilot.weights) + step))
