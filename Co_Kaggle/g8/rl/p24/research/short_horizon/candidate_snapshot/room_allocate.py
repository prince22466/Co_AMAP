"""One-stage room allocation for a receding-horizon HVAC research planner.

All thermal powers are kW; airflow is heat conductance (kW/K), not m³/s.
Current and predicted temperatures are Kelvin. A valve is equivalent to its
normalized flow contribution at full system water-pump pressure. The building
planner must realize simultaneous requests across AHUs using a shared pump.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Plant:
    air_per_peak: float
    water_per_valve: float
    min_peak: float = 1.0
    max_peak: float = 1.6
    min_damper: float = 0.1
    max_airflow: float = 18.5 * 1.2 * 1.006
    max_recirc: float = 0.7
    discharge_k: float = 308.15
    air_rho_cp: float = 1.2 * 1.006
    fan_eff: float = 0.9
    cool_cop: float = 3.5
    pump_coeff: float = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)

    def __post_init__(self):
        if not (0 < self.air_per_peak < math.inf and 0 < self.water_per_valve < math.inf
                and 0 < self.min_peak <= self.max_peak <= math.sqrt(10.0)
                and 0 <= self.min_damper <= 1.0 and 0 < self.max_airflow < math.inf
                and 0 <= self.max_recirc <= 0.7 and 280 <= self.discharge_k <= 350
                and 0 < self.air_rho_cp < math.inf and 0 < self.fan_eff <= 1.0
                and 0 < self.cool_cop < math.inf and 0 <= self.pump_coeff < math.inf):
            raise ValueError("Invalid physical bounds")


@dataclass(frozen=True)
class Allocation:
    run: bool
    sat: float
    recirc: float
    peak: float  # sqrt(physical fan static pressure Pa / 200 Pa)
    airflow: np.ndarray
    damper: np.ndarray
    valve: np.ndarray
    intercept: np.ndarray
    predicted_zone_k: np.ndarray
    supply: float
    fan_kw: float
    chiller_kw: float
    boiler_kw: float  # delivered heat, excludes tank storage and standby
    pump_kw: float  # local diagnostic; aggregate as max(valve)**2 * sum(valve)

    @property
    def electric_kw(self):
        return self.fan_kw + self.chiller_kw + self.pump_kw

    def normalized_air(self):
        """Return P23 gateway coding; shared water actions are not written here."""
        if not self.run:
            return 0, 1.0, -1.0, -1.0, -np.ones_like(self.damper)
        return (
            1, (self.sat - 295.0) / 10.0, 2.0 * self.recirc - 1.0,
            0.2 * self.peak**2 - 1.0, 2.0 * self.damper - 1.0,
        )


def recovery_floor(comfort_lower, steps_left, conservative_heat_k_per_step):
    """Backward lower envelope if the supplied recovery authority is realizable.

    This is only a conservative planner input, not a simulator guarantee. The
    caller should supply a lower bound that accounts for shared capacity, off
    latent loss, sensor delay and current uncertainty.
    """
    base = np.asarray(comfort_lower, dtype=float)
    rate = np.asarray(conservative_heat_k_per_step, dtype=float)
    if (not isinstance(steps_left, (int, np.integer)) or steps_left < 0
            or not np.all(np.isfinite(base)) or not np.all(np.isfinite(rate))
            or np.any(rate < 0)):
        raise ValueError("Invalid recovery envelope")
    return base - steps_left * rate


def _bounds(idle, gain, lower, upper, requested_recovery):
    free = np.asarray(idle, dtype=float)
    if free.ndim != 1 or not free.size:
        raise ValueError("Expected one-dimensional arrays of zones")
    g, lo, hi = (
        np.broadcast_to(np.asarray(x, dtype=float), free.shape)
        for x in (gain, lower, upper)
    )
    if requested_recovery is not None:
        lo = np.maximum(lo, np.broadcast_to(np.asarray(requested_recovery, dtype=float), free.shape))
    if (not all(np.all(np.isfinite(a)) for a in (free, g, lo, hi)) or np.any(g <= 0)):
        raise ValueError("Nonfinite state or nonpositive thermal gain")
    return free, g, lo, hi


def allocate_off(idle, gain, lower, upper, *, recovery_floor=None):
    """Return no forced ventilation if the idle trajectory is inside all bounds."""
    idle, _, lo, hi = _bounds(idle, gain, lower, upper, recovery_floor)
    if np.any((idle < lo) | (idle > hi)):
        return None
    zeros = np.zeros_like(idle)
    return Allocation(False, 305.0, 0.0, 0.0, zeros, zeros.copy(), zeros.copy(), zeros.copy(),
                      idle.copy(), 305.0, 0.0, 0.0, 0.0, 0.0)


def _for_supply(free, g, lo, hi, outside, returning, tank, p, sat, recirc,
                allow_chiller, prefer_low_reheat, weight_electric, weight_heat):
    mixed = outside + recirc * (returning - outside)
    supply = min(mixed, sat)
    if not allow_chiller and supply < mixed - 1e-8:
        return None
    discharge = max(0.0, p.discharge_k - supply)
    water = p.water_per_valve * max(0.0, tank - supply)

    # Eliminate nonnegative q (delivered reheat) from
    # max(0, (lo-free)/g + a*(lo-supply))
    # <= q <= min((hi-free)/g + a*(hi-supply), a*discharge, water).
    # All three nontrivial range tests have form C * a >= B.
    need = (lo - free) / g
    xs = lo - supply
    coeff = np.stack((hi - supply, discharge - xs, -xs))
    rhs = np.stack(((free - hi) / g, need, need - water))
    eps = 1e-9
    if np.any((np.abs(coeff) <= eps) & (rhs > eps)):
        return None
    wit = np.divide(rhs, coeff, out=np.zeros_like(coeff), where=np.abs(coeff) > eps)
    minimum_air = np.maximum(0.0, np.where(coeff > eps, wit, -np.inf).max(axis=0))
    maximum_air = np.where(coeff < -eps, wit, np.inf).min(axis=0)
    peak = max(p.min_peak, float(minimum_air.max()) / p.air_per_peak)
    if peak > p.max_peak + eps:
        return None
    peak = min(peak, p.max_peak)
    air_ceiling = p.air_per_peak * peak
    base_air = np.maximum(minimum_air, p.min_damper * air_ceiling)
    if (np.any(base_air > maximum_air + eps) or float(base_air.sum()) > p.max_airflow + eps
            or np.any(base_air > air_ceiling + eps)):
        return None

    # Cold heating: supply <= every comfort lower bound, so more air only
    # raises reheat, fan and chiller. Minimum air also minimizes peak pressure.
    # In warm/mixed operation, a higher air volume can replace some reheat.
    # Search a small same-peak alternative only when requested. This is a safe
    # candidate, not an assertion of a global optimum in mixed mode.
    alternatives = [base_air]
    if prefer_low_reheat and np.any(xs < -eps):
        kinks = np.divide(need, -xs, out=base_air.copy(), where=xs < -eps)
        warmer = np.maximum(base_air, np.minimum(kinks, np.minimum(air_ceiling, maximum_air)))
        if np.any(warmer - base_air > eps) and float(warmer.sum()) <= p.max_airflow + eps:
            alternatives.append(warmer)
    best = None
    for air in alternatives:
        heat = np.maximum(0.0, need + air * xs)
        if (np.any(heat > water + 1e-7) or np.any(heat > air * discharge + 1e-7)
                or np.any(heat > (hi - free) / g + air * (hi-supply) + 1e-7)):
            continue
        valve = np.clip(heat / water, 0.0, 1.0) if water > eps else np.zeros_like(heat)
        # Recompute after physical clipping so outputs always represent the action.
        heat = np.minimum(valve * water, air * discharge)
        interp = air * supply + heat
        next_k = (free + g * interp) / (1.0 + g * air)
        if np.any(next_k < lo - 1e-7) or np.any(next_k > hi + 1e-7):
            continue
        vol = float(air.sum())
        fan = vol * (200.0 * peak**2 * (2.0-recirc) / (1000.0 * p.fan_eff * p.air_rho_cp))
        chiller = vol * (mixed - supply) / p.cool_cop
        pump = p.pump_coeff * float(valve.max())**2 * float(valve.sum())
        candidate = Allocation(True, sat, recirc, peak, air,
                               np.clip(air / air_ceiling, p.min_damper, 1.0),
                               valve, interp, next_k, supply,
                               fan, chiller, float(heat.sum()), pump)
        cost = weight_electric * candidate.electric_kw + weight_heat * candidate.boiler_kw
        if best is None or cost < best[0]:
            best = cost, candidate
    return best


def allocate_stage(current, idle, gain, lower, upper, outside, returning, tank, *, plant,
                   recirc_candidates=(0.7,), sat_candidates=(305.0,),
                   recovery_floor=None, allow_chiller=True,
                   prefer_low_reheat=False, weight_electric=2.5, weight_heat=1.0):
    """Allocate the least-power candidate in the supplied SAT/recirc family.

    Returns None on infeasibility (including conflicts with recovery floors).
    Does not relax comfort bands, volume or pressure to force a candidate.
    Does not assert optimality across other SAT/recirc choices or future steps.
    """
    free, g, lo, hi = _bounds(idle, gain, lower, upper, recovery_floor)
    current = np.asarray(current, dtype=float)
    if current.shape != free.shape or not np.all(np.isfinite(current)):
        raise ValueError("Expected finite current state matching the zone count")
    if (not all(map(math.isfinite, (outside, returning, tank,weight_electric,weight_heat)))
            or min(weight_electric,weight_heat) < 0):
        raise ValueError("Invalid supply, tank or energy objective")
    if np.any(hi < lo):
        return None
    best = None
    for recirc in recirc_candidates:
        if not 0 <= recirc <= plant.max_recirc:
            raise ValueError("Recirculation outside plant bound")
        for sat in sat_candidates:
            if not 285.0 <= sat <= 305.0:
                raise ValueError("SAT outside action bounds")
            a = _for_supply(free,g,lo,hi,outside,returning,tank,plant,float(sat),float(recirc),
                            allow_chiller, prefer_low_reheat,weight_electric,weight_heat)
            if a is not None and (best is None or a[0] < best[0]):
                best = a
    return None if best is None else best[1]


def realize(allocation, idle, gain, outside, returning, tank, *, plant):
    """Apply the same command under a different modeled thermal/supply scenario.

    Returns (next_temperature, intercept, per-room delivered_reheat). Useful for
    declining a nominal allocation under alternate drift/tank/return forecasts.
    """
    free = np.asarray(idle, dtype=float)
    g = np.broadcast_to(np.asarray(gain, dtype=float), free.shape)
    a = allocation.airflow
    if free.shape != a.shape:
        raise ValueError("Zone mismatch")
    if not allocation.run:
        return free.copy(), np.zeros_like(free), np.zeros_like(free)
    mix = outside + allocation.recirc * (returning - outside)
    sat = min(allocation.sat,mix)
    heat = np.minimum(
        allocation.valve * plant.water_per_valve * max(0.0, tank-sat),
        a * max(0.0, plant.discharge_k-sat),
    )
    inter = a * sat + heat
    return (free + g*inter)/(1+g*a), inter, heat
