"""Small residual policy over the original V23 continuous command."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Residual:
    """Gate a SAT residual per running AHU, using only current observations."""

    kelvin: float
    heat_limit: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.kelvin) or not -2.0 <= self.kelvin <= 0.0:
            raise ValueError("SAT residual must be between -2 and 0 K")
        if self.heat_limit is not None and (
            not math.isfinite(self.heat_limit) or self.heat_limit < 0
        ):
            raise ValueError("Heat guard must be finite and nonnegative")

    def apply(self, baseline, obs, command):
        if not self.kelvin:
            return command
        continuous = command["continuous_action"].copy()
        discrete = command["discrete_action"]
        if self.heat_limit is not None:
            fallback = baseline._schedule_fallback(obs)
        for unit in baseline.ahus:
            index = unit["supply"]
            if index is None or not discrete[unit["run"]]:
                continue
            if self.heat_limit is not None:
                zones = [baseline._read_zone(obs, z, fallback) for z in unit["zones"]]
                # Missing zone temperatures shouldn't authorize a residual.
                if (not zones or any(z is None for z in zones)
                        or max(z["heating_error_k"] for z in zones) > self.heat_limit):
                    continue
            # V23 encodes 285–305 K as [-1, 1]. Do not alter run switches
            # or any other actuator; don't mutate the original action.
            value = float(continuous[index]) + self.kelvin / 10.0
            continuous[index] = max(-1.0, min(1.0, value))
        return {"continuous_action": continuous, "discrete_action": discrete}


# Predeclared policy family: V23, the fixed pilot control, other static
# amplitudes, and one reactive variant at each of -1 K and -2 K.
POLICIES = (
    Residual(0.0), Residual(-0.5), Residual(-1.0), Residual(-1.5), Residual(-2.0),
    Residual(-1.0, 0.5), Residual(-2.0, 0.5),
)
FIXED_CONTROL = Residual(-1.0)
COMPACT_POLICIES = tuple(POLICIES[i] for i in (0, 2, 4, 6))


def select_policy(returns, scenarios, policies=POLICIES):
    """Maximize undiscounted mean return on paired, training-only rollouts.

    The finite policy family is directly explored in the simulator; the
    learned policy is its reward-maximizing member, not a TD prediction.
    The earlier, typically simpler member wins a numerical tie.
    """
    from ..common.evaluation import SPLIT, comparison

    if set(returns) != set(policies):
        raise ValueError("Incomplete policy search")
    baseline = returns[POLICIES[0]]
    scenarios = list(scenarios)
    allowed = {f"building_train_{i}" for i in SPLIT["train"]}
    if ([r["scenario"] for r in baseline] != scenarios
            or not all(s.split("/")[0] in allowed for s in scenarios)):
        raise ValueError("Policy search can only score paired training scenarios")
    loss = {p: comparison(baseline, returns[p])["rl_loss"] for p in policies}
    winner = POLICIES[0]
    for candidate in policies[1:]:
        if loss[candidate] < loss[winner] - 1e-9:
            winner = candidate
    return winner, loss
