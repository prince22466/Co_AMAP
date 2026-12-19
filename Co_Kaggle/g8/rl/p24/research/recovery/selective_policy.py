"""Development-only P23 preheat experiments seeded by a causal room forecast."""
from collections import Counter, deque
import math
from pathlib import Path

import numpy as np

from Co_Kaggle.g8.rl.p10.checkpoint import load_policy as load_p10
from Co_Kaggle.g8.rl.p23.model import AdaptiveBuildingActor, AdaptiveMaterialZoneResponse

SOURCE_PATHS = (Path(__file__),)

LEAD_STEPS = 4
ROOM_LIMIT = 4
DEADLINE_BUFFER_K = 1.0
TARGET_PULSE_K = 0.85
REGULAR_PULSE_K = 0.45


class RecoveryResponse(AdaptiveMaterialZoneResponse):
    """Expose the exact causal idle prediction already computed by P23."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recovery_raw_history = deque(maxlen=5)

    def predict(self, *args, **kwargs):
        current, idle = super().predict(*args, **kwargs)
        self.recovery_idle = idle
        self.recovery_raw_history.append(self.last.copy())
        return current, idle


def select_late_rooms(current, finish, floor, room_limit=ROOM_LIMIT):
    """Select a deterministic capped cohort using deadline risk, not raw coldness."""
    eligible = np.flatnonzero(
        np.isfinite(current) & np.isfinite(finish)
        & (finish < floor - DEADLINE_BUFFER_K) & (current < floor - 2)
    )
    ranked = eligible[np.argsort(finish[eligible], kind="stable")]
    return ranked[:room_limit]


def additional_reheat(air, supply, valve, water_coefficient, observed_tank,
                      discharge_limit, pulse_kw, active):
    """Calculate a nonnegative pulse with unchanged fan/air-side commands.

    P23's valve is a normalized water-flow request relative to its 350 K
    reference. For this research arm the *increment* is clipped at the
    discharge limit and at the observed tank's full-valve capacity. No base
    valve is lowered here, even if its modeled output already exceeds the cap.
    """
    cap = water_coefficient * max(0.0, observed_tank - supply)
    if cap <= 1e-8:
        return valve, np.zeros_like(air)
    old_heat = valve * cap
    remaining = np.maximum(0.0, np.minimum(cap, air * (discharge_limit - supply)) - old_heat)
    addition = np.where(active, np.minimum(remaining, np.maximum(0.0, pulse_kw)), 0.0)
    return valve + addition / cap, addition


class SelectiveRecoveryActor(AdaptiveBuildingActor):
    """First-morning-only experimental override. Follow-through uses stock P23."""

    def __init__(self, parent, *, mode="fixed_air", forecast_kind="learned"):
        if mode not in ("fixed_air", "lead", "piggyback"):
            raise ValueError(f"Unknown selective recovery arm: {mode}")
        if forecast_kind not in ("learned", "area"):
            raise ValueError(f"Unknown room-screening method: {forecast_kind}")
        self.mode = mode
        self.forecast_kind = forecast_kind
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.recovery_counts = Counter()
        self.recovery_requests = []
        self._closed = False
        self._first_open_seen = False
        self._regular_pulse = False
        self._chosen = None
        self._active_pulse = None
        self._base_lower = None
        self._known_areas = None

    def _make_response(self, baseline, zones, temperature):
        self._known_areas = self._room_areas(baseline, zones)
        return RecoveryResponse(
            temperature, self.initial_gain(baseline, zones),
            adapt_memory=self.adapt_memory, tail_safe=self.tail_safe,
            adaptive_materials=self.adaptive_materials,
        )

    def targets(self, baseline, now, soon, people):
        low, high = super().targets(baseline, now, soon, people)
        self._active_pulse = None
        self._base_lower = None
        self._closed |= bool(now or soon)
        self._first_open_seen |= bool(now)
        self._regular_pulse = (
            self.mode == "piggyback" and bool(soon) and not self._first_open_seen
            and self._chosen is not None and bool(len(self._chosen))
        )
        if (
            self._closed or not self.ctx_weekday
            or self.hvac_id is None or self.hvac_id.is_ashp
            or self.response is None or self.ctx_outdoor is None
            or not 320.0 <= self.ctx_tank <= 350.01
        ):
            return low, high

        try:
            start = float(baseline.building_meta_data.get("morning_start_hour", 6.0))
        except (ValueError, TypeError):
            return low, high
        if not (1.0 <= start < 24.0 and math.isfinite(self.ctx_hod)):
            return low, high
        lead = (start - 1.0 - self.ctx_hod) * 12.0
        # The standard P23 lookahead is 1 hour, in 5-minute decisions.
        # Tolerance covers the small sin/cos reconstruction error.
        if not 0.001 < lead <= LEAD_STEPS + 0.001:
            return low, high
        idle_steps = max(1, int(round(lead)))
        floor, _ = baseline.comfort
        current = self.response.prev_current
        idle = self.response.recovery_idle
        outdoor = np.concatenate([
            np.full(len(unit["zones"]), temp)
            for unit, temp in zip(baseline.ahus, self.ctx_outdoor, strict=True)
        ])
        cold = outdoor < floor - 8.0
        self.recovery_counts["screened_steps"] += 1
        if self.forecast_kind == "learned":
            from .staged_forecast import forecast_finish

            history = self.response.recovery_raw_history
            if self._known_areas is None or len(history) != 5:
                return low, high
            drift = (history[-1] - history[0]) / 4.0
            finish = np.asarray(forecast_finish(
                history[-1], outdoor, idle_steps=idle_steps, heat_steps=12, floor_k=floor,
                idle_drift_k_per_step=drift, room_area_cells=self._known_areas,
            ), dtype=float)
            if finish.shape != current.shape:
                raise ValueError("The recovery forecast must return one value per room")
            finish = np.where(cold, finish, np.nan)
        else:
            if self._known_areas is None:
                return low, high
            finish = None

        if self._chosen is None:
            if finish is None:
                eligible = np.flatnonzero(cold & (current < floor - 2))
                # Visible VAV temperature and zone-map area only; no
                # room occupancy or final-temperature labels.
                raw = getattr(self.response, "last", current)
                rank = self._known_areas[eligible] * np.maximum(0., floor - raw[eligible])
                self._chosen = eligible[np.argsort(-rank, kind="stable")[:ROOM_LIMIT]]
            else:
                self._chosen = select_late_rooms(current, finish, floor)
            self.recovery_counts["rooms_selected"] += len(self._chosen)
            sensor_names = {idx: name for name, idx in baseline.fields.items()
                            if name.startswith("VAV_") and name.endswith("_zone_air_temperature_sensor")}
            names = [
                sensor_names.get(z["temperature"], str(z["temperature"]))
                for unit in baseline.ahus for z in unit["zones"]
            ]
            self.recovery_requests.append({
                "event": "cohort_frozen", "hour": self.ctx_hod, "idle_steps": idle_steps,
                "rooms": [{"room_index": int(i), "sensor": names[i],
                           "initial_current_k": float(current[i]),
                           "area_cells": None if self._known_areas is None else float(self._known_areas[i]),
                           "forecast_finish_k": None if finish is None else float(finish[i])}
                          for i in self._chosen],
            })

        selected = np.zeros_like(cold)
        selected[self._chosen] = True
        selected &= cold & (current < floor - 2)
        pulse = np.zeros_like(current)
        if finish is None:
            pulse[selected] = np.minimum(1.50, (floor - 2 - current[selected]) / idle_steps)
        else:
            selected &= finish < floor - DEADLINE_BUFFER_K
            pulse[selected] = np.clip(
                .30 * (floor - DEADLINE_BUFFER_K - finish[selected]), .20, TARGET_PULSE_K,
            )
        self.recovery_counts["eligible_room_steps"] += int(np.sum(pulse > 0))
        if self.mode == "fixed_air":
            self._active_pulse = pulse
            return low, high

        # In the lead arm P23 may start a unit to serve selected rooms. All
        # non-selected thermostat targets and ventilation limits are unchanged.
        want = np.minimum(floor - 2, idle[selected] + pulse[selected])
        change = np.maximum(want - low[selected], 0.0)
        if not np.any(change > 1e-8):
            return low, high
        if self.mode == "piggyback":
            self._base_lower = low
        proposal = np.array(low, copy=True)
        proposal[selected] += change
        self.recovery_counts["target_change_steps"] += 1
        self.recovery_counts["room_target_changes"] += int(np.sum(change > 1e-8))
        self.recovery_requests.append({
            "event": "lead_target_request", "hour": self.ctx_hod,
            "room_indices": np.flatnonzero(selected)[change > 1e-8].tolist(),
            "added_target_k": change[change > 1e-8].tolist(),
        })
        return proposal, high

    def _pre_recovery_targets(self, outside, current, idle, sl, baseline):
        normal = super()._pre_recovery_targets(outside, current, idle, sl, baseline)
        if normal is None or not self._regular_pulse:
            return normal
        low, high, flush = normal
        floor, _ = baseline.comfort
        if flush or outside >= floor - 8.0:
            return normal
        eligible = np.isin(np.arange(sl.start, sl.stop), self._chosen)
        eligible &= current < floor - 1.0
        # Continue a small forward bias only when stock P23 is already in
        # its ordinary warm-up trajectory, without raising the comfort band.
        changed = np.maximum(0.0, np.minimum(REGULAR_PULSE_K, floor - low))
        changed = np.where(eligible, changed, 0.0)
        if not np.any(changed > 1e-8):
            return normal
        self.recovery_counts["regular_ahu_bias_steps"] += 1
        self.recovery_counts["regular_room_bias_steps"] += int(np.sum(changed > 1e-8))
        self.recovery_requests.append({
            "event": "regular_recovery_bias", "hour": self.ctx_hod,
            "room_indices": (sl.start + np.flatnonzero(changed > 1e-8)).tolist(),
            "added_target_k": changed[changed > 1e-8].tolist(),
        })
        return low + changed, high, flush

    def dispatch(self, unit, outside, current, demand, lower, low, high,
                 continuous, discrete, *, flush_only=False):
        sl = self.slices.get(id(unit))
        if self._base_lower is not None and sl is not None:
            gain = self.response.gain[sl]
            idle = low - gain * lower
            old_lower = (self._base_lower[sl] - idle) / gain
            original_demand = np.clip(np.zeros_like(lower), old_lower, (high - idle) / gain)
            # P23's exact off-window dispatch predicate, before any changes to
            # this AHU's commands. A selected room cannot start an idle fan.
            if np.max(np.abs(original_demand)) < 0.06:
                zero = np.zeros_like(current)
                self.recovery_counts["idle_ahu_vetoes"] += 1
                return zero, zero, zero
        air, intercept, valve = super().dispatch(
            unit, outside, current, demand, lower, low, high,
            continuous, discrete, flush_only=flush_only,
        )
        if self._active_pulse is None or sl is None or not discrete[unit["run"]]:
            return air, intercept, valve
        pulse = self._active_pulse[sl]
        local = pulse > 0
        if not local.any():
            return air, intercept, valve
        # Outside the comfort/lookahead window P23 uses its P10-derived
        # dispatch with mean return temperature, including limit projection.
        recirc = (continuous[unit["recirc"]] + 1.0) / 2.0
        sat = 295.0 + 10.0 * continuous[unit["supply"]]
        supply = min(sat, recirc * float(current.mean()) + (1.0 - recirc) * outside)
        water_next = self.hvac_id.estimate_next_tank(self.ctx_tank, self.instant_boiler)
        requested_kw = pulse * (1.0 + self.response.gain[sl] * air) / self.response.gain[sl]
        added_valve, added_kw = additional_reheat(
            air, supply, valve, self.WATER, water_next, self.DISCHARGE, requested_kw, local,
        )
        changed = added_kw > 1e-8
        self.recovery_counts["coils_screened_existing_air"] += int(local.sum())
        if not changed.any():
            return air, intercept, valve
        self.recovery_counts["ahu_pulse_steps"] += 1
        self.recovery_counts["coil_pulse_steps"] += int(changed.sum())
        self.recovery_requests.append({
            "event": "fixed_air_water_pulse", "hour": self.ctx_hod,
            "room_indices": (sl.start + np.flatnonzero(changed)).tolist(),
            "added_model_kw": added_kw[changed].tolist(),
        })
        # Keep P23's pending-power conversion and its subsequent tank feedback
        # consistent with the final valve command.
        return air, intercept + (added_valve - valve) * self.WATER * (350.0 - supply), added_valve


def load_actor():
    return SelectiveRecoveryActor(load_p10().parent, mode="fixed_air")


def load_lead_actor():
    return SelectiveRecoveryActor(load_p10().parent, mode="lead")


def load_area_lead_actor():
    return SelectiveRecoveryActor(load_p10().parent, mode="lead", forecast_kind="area")


def load_piggyback_actor():
    return SelectiveRecoveryActor(load_p10().parent, mode="piggyback")
