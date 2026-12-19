"""Research-only estimate of the P23 arrival temperature in heating mode.

A ramp represents P23's rising room target as the deadline approaches. Actual
warming is limited by area-scaled capacity and falling discharge headroom, with
a soft activation gate for the initially idle portion of P23's recovery window.
The model is open loop and uses no future realized actions, weather, or labels.
It is not a forecast of the result of an earlier-start intervention.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RecoveryParameters:
    capacity_rate: float = 0.125
    area_exponent: float = 0.75
    outdoor_derate: float = 0.010
    tracking_gain: float = 1.0
    activation_bias: float = 8.0
    urgency_slope: float = 4.0
    warm_air_drag: float = 0.010


# Physical starting values for reproducible fitting; the fitted values and
# evidence for their domain of applicability are in the development receipt.
PRIOR = RecoveryParameters()
CALIBRATED = RecoveryParameters(
    capacity_rate=0.1818572605831004,
    area_exponent=0.6931130552717361,
    outdoor_derate=0.017472092120848534,
    tracking_gain=1.0409092057247444,
    activation_bias=8.354111895834123,
    urgency_slope=8.46468704710226,
    warm_air_drag=1.7587707065051944e-22,
)
LOWER_MARGIN_K = 0.5110554143125683


def forecast_trajectory(
    current_k, outdoor_k, *, idle_steps, heat_steps=12, floor_k=294.0,
    room_area_cells=None, idle_drift_k_per_step=None, parameters=None,
):
    """Return one temperature row after each modeled heating solve.

    Inputs are ordered identically by room. The floor is the applicable comfort
    minimum, area is from the visible zone map, and optional drift is a causal
    current estimate. Fractional idle steps are allowed for time decoding.
    Twelve stages correspond to the ordinary one-hour preheat schedule.
    """
    if parameters is None:
        parameters = CALIBRATED
    current = np.asarray(current_k, dtype=float)
    outdoor = np.broadcast_to(np.asarray(outdoor_k, dtype=float), current.shape)
    area = np.broadcast_to(2000.0 if room_area_cells is None else room_area_cells, current.shape)
    if current.ndim != 1 or not current.size or not np.all(np.isfinite(current)):
        raise ValueError("current_k must contain finite values for a nonempty vector of rooms")
    if not np.all(np.isfinite(outdoor)) or not np.all(np.isfinite(area)) or np.any(area <= 0):
        raise ValueError("outdoor temperature and positive zone-map area must be finite")
    if not np.isfinite(floor_k) or not np.isfinite(idle_steps) or idle_steps < 0:
        raise ValueError("comfort floor and idle steps must be valid")
    if not isinstance(heat_steps, (int, np.integer)) or not 1 <= heat_steps <= 12:
        raise ValueError("heat_steps must be an integer from 1 to 12")
    if idle_drift_k_per_step is None:
        drift = -0.003 * np.maximum(0.0, current - outdoor)
    else:
        drift = np.broadcast_to(np.asarray(idle_drift_k_per_step, dtype=float), current.shape)
        if not np.all(np.isfinite(drift)):
            raise ValueError("idle drift must be finite")
    drift = np.clip(drift, -0.35, 0.05)
    # Raw VAV observation predates the action clock by one thermal solve.
    start = current + (float(idle_steps) + 1.0) * drift
    x = start.copy()
    # A bigger room has more inertia per identical VAV capacity. Colder
    # outside air takes a larger share of available heat to temper.
    mass = (2000.0 / area) ** parameters.area_exponent
    outside_factor = np.clip(1.0 - parameters.outdoor_derate * (273.15 - outdoor), 0.3, 1.25)
    output = np.empty((heat_steps, current.size), dtype=float)
    for h in range(heat_steps):
        remaining = heat_steps - h
        stage = 12 - remaining
        loss = drift - parameters.warm_air_drag * (x - start)
        target_rate = np.maximum(0.0, (float(floor_k) + 0.10 - x) / remaining - loss)
        capacity = np.maximum(0.075, parameters.capacity_rate * mass * outside_factor * (308.15 - x))
        urgency = np.maximum(0.0, float(floor_k) - x) / (12.0 * capacity)
        logits = np.clip(stage - parameters.activation_bias + parameters.urgency_slope * urgency, -25.0, 25.0)
        activation = 1.0 / (1.0 + np.exp(-logits))
        delivered = activation * np.minimum(parameters.tracking_gain * target_rate, capacity)
        x = x + loss + delivered
        output[h] = x
    return output


def forecast_finish(current_k, outdoor_k, *, conservative=False, **kwargs):
    """Return predicted temperature after the last requested heating solve."""
    finish = forecast_trajectory(current_k, outdoor_k, **kwargs)[-1]
    return finish - LOWER_MARGIN_K if conservative else finish
