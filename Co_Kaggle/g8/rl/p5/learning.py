"""Paired finite-difference policy gradients with rotating training weather."""
from collections import defaultdict

import numpy as np

from .model import SIZE


def scenario_batch(training, update, seed):
    """One case per building; visit every training case once per five updates."""
    buildings = defaultdict(dict)
    for scenario in training:
        building, trace = scenario.split("/")
        buildings[building][trace.rsplit("_", 1)[0]] = scenario
    climates = sorted(next(iter(buildings.values())))
    if len(climates) != 5 or any(sorted(table) != climates for table in buildings.values()):
        raise ValueError("Expected matching weather stations across training buildings")
    cycle, offset = divmod(update - 1, len(climates))
    order = np.random.default_rng([seed, cycle]).permutation(climates)
    return [buildings[b][order[(i + offset) % len(order)]] for i, b in enumerate(sorted(buildings))]


def sample_directions(rng, count):
    # Orthogonal perturbations explore distinct directions in this update.
    basis, diag = np.linalg.qr(rng.normal(size=(SIZE, count)))
    return (basis * np.sign(np.diag(diag))).T * np.sqrt(SIZE)


def policy_step(weights, directions, plus, minus, sigma, learning_rate):
    """Minimize paired raw mean loss. Limit the distance of each policy step."""
    # Subtract within each scenario before averaging across the four buildings.
    slopes = (plus - minus).mean(axis=1) / (2 * sigma)
    gradient = slopes @ directions / len(directions)
    # Express slopes in units of 0.01 loss. The norm cap limits large updates
    # but still lets negligible or zero differences produce small or zero steps.
    scaled = gradient / .01
    if not np.isfinite(scaled).all():
        raise ValueError("Nonfinite return gradient")
    return weights - learning_rate * scaled / max(1., np.linalg.norm(scaled))
