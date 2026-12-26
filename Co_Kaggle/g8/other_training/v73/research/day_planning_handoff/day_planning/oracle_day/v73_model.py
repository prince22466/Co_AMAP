"""Independent NumPy-only hierarchical residual controller model for V73.

This module is a *policy network*, not a simulator or safety certificate. It
receives only causal public controller features; legal physical control and
emergency handling must remain external on the exact V71 parent. The network
never observes reward during deployment.  A zero-head initialization is an
exact native-policy no-op when composed with the bounded projection/selector.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

FORMAT = "v73-structured-room-ahu-plant-residual-v1"

# Feature *dimensions* are fixed here, not per-building values. Integration must
# derive each from the named causal gateway/parent-controller quantity with
# published physical-unit normalization. Optional unavailable quantities use
# explicit availability features; unsupported mappings/invalid numeric inputs
# must fall back outside the network, not invent metered values.
ROOM_FEATURES = (
    "native_current_vs_comfort", "native_idle_vs_comfort", "measured_vs_comfort",
    "measured_delta_over_band", "gain_normalized_by_nominal_room_dose",
    "thermal_memory", "prediction_sigma_over_band", "innovation_heat_over_band",
    "thermal_response_stable", "native_target_low_vs_comfort",
    "native_target_high_vs_comfort", "native_heat_demand_over_band",
    "native_cool_demand_over_band", "native_inferred_vacant",
    "native_vacancy_confidence_error_normalized", "native_vacancy_evidence_available",
    "previous_room_air_command_fraction", "previous_effective_water_valve",
    "slab_gap_over_band", "area_share_of_ahu",
)
AHU_FEATURES = (
    "outdoor_vs_comfort", "return_vs_comfort", "supported_flow_per_room_nominal",
    "previous_ahu_commanded_flow_fraction", "previous_sat_vs_comfort",
    "previous_recirc_fraction", "previous_fan_pressure_fraction",
    "mean_native_heat_demand_over_band", "mean_native_cool_demand_over_band",
    "native_inferred_vacant_fraction", "min_room_distance_to_lower_over_band",
    "min_room_distance_to_upper_over_band",
)
PLANT_FEATURES = (
    "measured_tank_fraction_of_legal_span", "tank_measurement_available",
    "observed_tank_slew_per_legal_span", "tank_slew_available",
    "instant_boiler_identified", "heat_pump_identified", "gateway_people_per_room",
    "native_comfort_now", "native_comfort_soon", "native_empty_standby",
    "native_end_of_day_off", "native_holiday_probability",
    "public_opening_hours_normalized_by_day", "clock_sin", "clock_cos",
    "native_weekday",
)
RESOURCE_FEATURES = ("sat", "recirculation", "fan_pressure", "total_air", "total_reheat")
ROOM_OUTPUTS = ("low_target_signed_adjustment", "high_target_signed_adjustment")
HIDDEN = 6

# Small shared encoders and output heads; independent of number/order of rooms.
PARAM_SHAPES = (
    ("room.W", (len(ROOM_FEATURES), HIDDEN)), ("room.b", (HIDDEN,)),
    ("ahu.W", (2 * HIDDEN + len(AHU_FEATURES), HIDDEN)), ("ahu.b", (HIDDEN,)),
    ("plant.W", (2 * HIDDEN + len(PLANT_FEATURES), HIDDEN)), ("plant.b", (HIDDEN,)),
    ("room_head.W", (3 * HIDDEN, len(ROOM_OUTPUTS))), ("room_head.b", (len(ROOM_OUTPUTS),)),
    ("ahu_head.W", (2 * HIDDEN, len(RESOURCE_FEATURES))), ("ahu_head.b", (len(RESOURCE_FEATURES),)),
    ("plant_head.W", (HIDDEN, len(RESOURCE_FEATURES))), ("plant_head.b", (len(RESOURCE_FEATURES),)),
)
PARAM_COUNT = sum(int(np.prod(shape)) for _, shape in PARAM_SHAPES)
PARAM_SLICES: dict[str, slice] = {}
_offset = 0
for _name, _shape in PARAM_SHAPES:
    _length = int(np.prod(_shape))
    PARAM_SLICES[_name] = slice(_offset, _offset + _length)
    _offset += _length
assert _offset == PARAM_COUNT
HEAD_MASK = np.zeros(PARAM_COUNT, dtype=bool)
for _name, _sl in PARAM_SLICES.items():
    if "_head." in _name:
        HEAD_MASK[_sl] = True
HEAD_MASK.setflags(write=False)


def validate_theta(theta: np.ndarray) -> np.ndarray:
    """Return immutable canonical 64-bit parameter vector, rejecting bad inputs."""
    v = np.asarray(theta, dtype=np.float64)
    if v.shape != (PARAM_COUNT,) or not np.isfinite(v).all():
        raise ValueError(f"expected finite V73 parameter vector ({PARAM_COUNT},)")
    v = np.array(v, dtype='<f8', copy=True)
    v.setflags(write=False)
    return v


def theta_digest(theta: np.ndarray) -> str:
    return hashlib.sha256(validate_theta(theta).tobytes()).hexdigest()


def initial_theta(seed: int = 0) -> np.ndarray:
    """Random shared context encoders, exactly zero action heads. No hand-fit policy."""
    rng = np.random.default_rng(seed)
    v = np.zeros(PARAM_COUNT, dtype=np.float64)
    for name, shape in PARAM_SHAPES:
        if name.endswith('.W') and '_head.' not in name:
            # Standard variance-preserving initialization. Heads stay exactly 0.
            limit = np.sqrt(6.0 / (shape[0] + shape[1]))
            v[PARAM_SLICES[name]] = rng.uniform(-limit, limit, size=shape).reshape(-1)
    return validate_theta(v)


def unpack(theta: np.ndarray) -> dict[str, np.ndarray]:
    v = validate_theta(theta)
    return {name: v[PARAM_SLICES[name]].reshape(shape) for name, shape in PARAM_SHAPES}


def _matrix(x, width, name):
    q = np.asarray(x, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != width or q.shape[0] == 0 or not np.isfinite(q).all():
        raise ValueError(f"{name} must be finite nonempty [n,{width}]")
    return q


def _pool_rooms(enc: np.ndarray, group: np.ndarray, n_ahu: int) -> np.ndarray:
    # No room order/ID dependence: every room contributes via commutative sums
    # and coordinate maxima.  Reject unassigned/empty groups, don't pad labels.
    means = np.zeros((n_ahu, enc.shape[1]), dtype=np.float64)
    maximum = np.full_like(means, -np.inf)
    counts = np.bincount(group, minlength=n_ahu)
    if np.any(counts == 0):
        raise ValueError("AHU with no mapped room")
    np.add.at(means, group, enc)
    np.maximum.at(maximum, group, enc)
    return np.concatenate((means / counts[:, None], maximum), axis=1)


def forward(theta: np.ndarray, room_features, ahu_features, plant_features, room_to_ahu) -> dict[str, np.ndarray]:
    """Shared permutation-equivariant low-dimensional policy.

    Inputs are dimensionless causal features, no room/layout/station identity
    and no private room-occupancy labels. Output room signed target residuals
    and AHU/plant signed resource preferences, all finite within [-1,1].
    The external native safety layer decides whether any action is admissible.
    """
    w = unpack(theta)
    R = _matrix(room_features, len(ROOM_FEATURES), 'room_features')
    A = _matrix(ahu_features, len(AHU_FEATURES), 'ahu_features')
    P = np.asarray(plant_features, dtype=np.float64)
    ix0 = np.asarray(room_to_ahu)
    if P.shape != (len(PLANT_FEATURES),) or not np.isfinite(P).all():
        raise ValueError('invalid plant feature vector')
    if ix0.shape != (len(R),) or ix0.dtype.kind not in 'iu' or np.any(ix0 < 0) or np.any(ix0 >= len(A)):
        raise ValueError('invalid public AHU room mapping')
    ix = ix0.astype(np.int64, copy=False)
    # Smooth bounded preprocessing for dimensionless large excursions. No
    # training-data distribution or measured future information is required.
    er = np.tanh(np.tanh(R) @ w['room.W'] + w['room.b'])
    ea_input = np.concatenate((_pool_rooms(er, ix, len(A)), np.tanh(A)), axis=1)
    ea = np.tanh(ea_input @ w['ahu.W'] + w['ahu.b'])
    ep_in = np.concatenate((ea.mean(axis=0), ea.max(axis=0), np.tanh(P)))
    ep = np.tanh(ep_in @ w['plant.W'] + w['plant.b'])
    er_dec = np.concatenate((er, ea[ix], np.broadcast_to(ep, (len(R), HIDDEN))), axis=1)
    ea_dec = np.concatenate((ea, np.broadcast_to(ep, (len(A), HIDDEN))), axis=1)
    r_out = np.tanh(er_dec @ w['room_head.W'] + w['room_head.b'])
    a_out = np.tanh(ea_dec @ w['ahu_head.W'] + w['ahu_head.b'])
    p_out = np.tanh(ep @ w['plant_head.W'] + w['plant_head.b'])
    # Mean combination rather than a sum keeps the declared resource box.
    resource = 0.5 * (a_out + p_out[None, :])
    return {'room': r_out, 'ahu': a_out, 'plant': p_out, 'resource': resource}


def bounded_targets(native_lo, native_hi, room_residual, real_low, real_high,
                    active_mask, *, preopening=False, allow_relaxation=False):
    """Project learned targets into original physical room comfort constraints.

    The native occupancy classifier and vacancy/holiday decisions are never
    replaced; inactive/inferred-vacant rows stay byte-identical.  In initial
    conservative training, shifts may only tighten native occupied bands or
    move preopening recovery toward the true comfort edge, never expand a
    native setback. Optional in-band relaxation is an explicit external
    experiment switch, off by default, not an inferred permission.

    This is only an upstream projection. It does NOT prove closed-loop room
    comfort, and the final native emergency/actuator/verification path remains.
    Zero network output exactly preserves original input arrays and dtype.
    """
    lo_in = np.asarray(native_lo)
    hi_in = np.asarray(native_hi)
    d = np.asarray(room_residual, dtype=np.float64)
    active = np.asarray(active_mask, dtype=bool)
    if (lo_in.shape != hi_in.shape or lo_in.ndim != 1 or d.shape != (len(lo_in), 2)
            or active.shape != lo_in.shape or lo_in.dtype.kind != 'f' or hi_in.dtype.kind != 'f'
            or not np.isfinite(lo_in).all() or not np.isfinite(hi_in).all()
            or not np.isfinite(d).all() or np.any(np.abs(d) > 1.)
            or np.any(lo_in > hi_in) or not np.isfinite([real_low, real_high]).all()
            or not real_low < real_high):
        raise ValueError('invalid native target/scalar/residual contract')
    if not np.any(d) or not np.any(active):
        return lo_in.copy(), hi_in.copy()
    lo = lo_in.astype(np.float64, copy=True)
    hi = hi_in.astype(np.float64, copy=True)
    old_lo, old_hi = lo.copy(), hi.copy()
    mid = 0.5 * (real_low + real_high)
    dl, dh = d[:, 0], d[:, 1]
    if preopening:
        # Do not invent a new recovery start or relax existing glide-path
        # targets. Only tighten a broad existing native recovery target.
        lo += np.maximum(dl, 0.) * np.maximum(0., np.minimum(real_low, old_hi) - old_lo)
        hi -= np.maximum(-dh, 0.) * np.maximum(0., old_hi - np.maximum(real_high, old_lo))
        # For a single native interval entirely above/below comfort, the
        # moves cannot cross the other unchanged endpoint. Guard anyway.
        valid = active & (lo <= hi)
    else:
        # Do not treat unusual already-relaxed native standby or inference
        # bands as regular occupied targets. Their behavior remains native.
        valid = active & (old_lo >= real_low) & (old_hi <= real_high) & (old_lo <= mid) & (old_hi >= mid)
        lo += np.maximum(dl, 0.) * np.maximum(0., mid - old_lo)
        hi -= np.maximum(-dh, 0.) * np.maximum(0., old_hi - mid)
        if allow_relaxation:
            lo -= np.maximum(-dl, 0.) * np.maximum(0., old_lo - real_low)
            hi += np.maximum(dh, 0.) * np.maximum(0., real_high - old_hi)
        valid &= (lo >= real_low) & (hi <= real_high) & (lo <= hi)
    outlo = np.where(valid, lo, old_lo).astype(lo_in.dtype, copy=False)
    outhi = np.where(valid, hi, old_hi).astype(hi_in.dtype, copy=False)
    # Casting to float32 at an exact non-representable bound may cross it.
    # Reject (rather than clip across the actual emitted band) such a row.
    if not preopening:
        good = (~valid) | ((outlo >= real_low) & (outhi <= real_high) & (outlo <= outhi))
        outlo = np.where(good, outlo, lo_in).astype(lo_in.dtype, copy=False)
        outhi = np.where(good, outhi, hi_in).astype(hi_in.dtype, copy=False)
    return outlo, outhi


def choose_resource_candidate(native_costs, normalized_features, preference, eligible, incumbent):
    """Choose among native finite candidates using an external safety mask.

    Features are signed normalized physical resource quantities within [-1,1]
    using equipment limits, not true measured future costs.  The correction
    is bounded by the current finite native menu spread (no city-specific
    scalar). The native incumbent participates at exact original score.
    Never make an invalid/native-infinite/ineligible option admissible.  The
    mask and incumbent selection must come from the separate native/control
    safety logic, not the learned model. No-output policy returns incumbent.
    """
    cost = np.asarray(native_costs, dtype=np.float64)
    feature = np.asarray(normalized_features, dtype=np.float64)
    bias = np.asarray(preference, dtype=np.float64)
    ok = np.asarray(eligible, dtype=bool)
    n = len(RESOURCE_FEATURES)
    if (cost.ndim != 1 or not len(cost) or feature.shape != (len(cost), n)
            or bias.shape != (n,) or ok.shape != cost.shape or type(incumbent) not in (int, np.int32, np.int64)
            or not 0 <= incumbent < len(cost) or not np.isfinite(feature).all()
            or not np.isfinite(bias).all() or np.any(np.abs(feature) > 1.) or np.any(np.abs(bias) > 1.)
            or np.isnan(cost).any() or np.isneginf(cost).any()):
        raise ValueError('invalid resource candidate contract')
    i = int(incumbent)
    if not ok[i] or not np.isfinite(cost[i]) or not np.any(bias):
        return i
    legal = ok & np.isfinite(cost)
    if legal.sum() <= 1:
        return i
    spread = float(cost[legal].max() - cost[legal].min())
    if not np.isfinite(spread) or spread <= 0.:
        return i
    # Difference from native anchor; bounded to one native spread.
    adjustment = np.clip((feature - feature[i]) @ bias / n, -1., 1.) * spread
    adjusted = np.where(legal, cost + adjustment, np.inf)
    j = int(np.argmin(adjusted))
    return j if adjusted[j] < adjusted[i] else i


def checkpoint(theta: np.ndarray, *, parent_sha256: str, provenance: Mapping | None = None):
    v = validate_theta(theta)
    if len(parent_sha256) != 64 or any(c not in '0123456789abcdef' for c in parent_sha256):
        raise ValueError('checkpoint must pin an exact V71 SHA-256')
    return dict(format=FORMAT, parent_version=71, target_version=73,
                parent_sha256=parent_sha256, param_count=PARAM_COUNT,
                feature_contract={'room': list(ROOM_FEATURES), 'ahu': list(AHU_FEATURES),
                                  'plant': list(PLANT_FEATURES), 'resource': list(RESOURCE_FEATURES)},
                parameter_sha256=theta_digest(v), theta=v.tolist(),
                provenance=dict(provenance or {}))


def load_checkpoint(artifact: Mapping | str | Path, *, parent_sha256: str) -> np.ndarray:
    c = json.loads(Path(artifact).read_text()) if isinstance(artifact, (str, Path)) else artifact
    if (c.get('format') != FORMAT or c.get('parent_version') != 71 or c.get('target_version') != 73
            or c.get('parent_sha256') != parent_sha256 or c.get('param_count') != PARAM_COUNT
            or c.get('feature_contract') != {'room': list(ROOM_FEATURES), 'ahu': list(AHU_FEATURES),
                                             'plant': list(PLANT_FEATURES), 'resource': list(RESOURCE_FEATURES)}):
        raise ValueError('wrong learned policy architecture or parent fingerprint')
    v = validate_theta(c.get('theta'))
    if theta_digest(v) != c.get('parameter_sha256'):
        raise ValueError('parameter digest mismatch')
    return v


def set_controller_weights(controller_class, theta, *, enabled=True):
    """Set parameters BEFORE constructing a fresh integrated V73 actor.

    The future standalone V73 notebook must define the exact model format and
    actor constructor which copies these globals into immutable episode state.
    This deliberately rejects V68/V71/V72 or an incompletely built notebook.
    """
    g = controller_class.__init__.__globals__
    if g.get('V73_MODEL_FORMAT') != FORMAT or g.get('V73_PARAM_COUNT') != PARAM_COUNT:
        raise ValueError('not the integrated V73 controller entry point')
    g['V73_THETA'] = validate_theta(theta)
    g['V73_ENABLED'] = bool(enabled)

