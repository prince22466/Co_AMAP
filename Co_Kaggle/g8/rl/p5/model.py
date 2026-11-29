"""Continuous two-head policy around P4 Run 2's guarded V23 controller."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..p4.ahu import AdaptiveSAT


ANCHOR = AdaptiveSAT(2, 4, 0.45, "temperate")
FEATURES = ("bias", "outdoor", "cooling", "heating", "occupied", "preoccupancy")
SIZE = 2 * len(FEATURES)


def context(baseline, obs):
    fallback = baseline._schedule_fallback(obs)
    outdoor, cooling, heating = [], [], []
    for unit in baseline.ahus:
        temperature = baseline._outdoor_temperature(obs, unit["outdoor"])
        if math.isfinite(temperature):
            outdoor.append(temperature)
        for zone in unit["zones"]:
            state = baseline._read_zone(obs, zone, fallback)
            if state is not None:
                cooling.append(state["cooling_error_k"])
                heating.append(state["heating_error_k"])
    now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
    soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
    occupied = now > .5 if math.isfinite(now) else fallback == baseline.comfort
    return np.array([1., np.clip((np.mean(outdoor) - 293.) / 15., -1., 1.) if outdoor else 0.,
                     min(max(cooling, default=0.) / 3., 1.), min(max(heating, default=0.) / 3., 1.),
                     float(occupied), float(not occupied and soon > .5)])


@dataclass(frozen=True)
class ResidualActor:
    weights: tuple[float, ...] = (0.,) * SIZE

    def __post_init__(self):
        if np.shape(self.weights) != (SIZE,) or not np.isfinite(self.weights).all():
            raise ValueError(f"Expected {SIZE} finite policy weights")

    def settings(self, features):
        margin_head, supply_head = np.tanh(np.reshape(self.weights, (2, -1)) @ features)
        margin = ANCHOR.margin + 0.45 * margin_head
        offset = 2. * supply_head
        return AdaptiveSAT(ANCHOR.base + offset, ANCHOR.high + offset, margin, ANCHOR.mode)

    def apply(self, baseline, obs, command):
        if not any(self.weights):
            return ANCHOR.apply(baseline, obs, command)
        settings = self.settings(context(baseline, obs))
        return settings.apply(baseline, obs, command)
