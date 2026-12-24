"""Causal Campaign6 feature contract and exact measured continuation labels."""
import math
import numpy as np

COMPONENTS = ("energy", "carbon", "comfort")
GLOBAL_NAMES = (
    "remaining_steps_to_fixed_cutoff", "hour_sin", "hour_cos", "hour_valid",
    "weekday", "occupied_schedule_now", "occupied_schedule_soon",
    "inferred_empty", "inferred_eod_off", "observed_people", "people_valid",
    "tank_K", "tank_valid", "time_until_occupancy_h", "time_until_occupancy_valid",
    "morning_h", "evening_h", "comfort_low_K", "comfort_high_K",
    "building_zone_count", "building_ahu_count", "outside_mean_K",
    "outside_min_K", "outside_max_K", "boiler_armed", "instant_boiler",
    "instant_boiler_valid", "previous_tank_K", "previous_tank_valid",
    "previous_tank_command_K", "previous_tank_command_valid", "ever_heated",
    "log1p_steps_since_heat", "previous_command_valid", "previous_total_air",
    "previous_peak_valve", "previous_total_intercept", "previous_water_run",
    "holiday_probability", "holiday_mode",
)
BUILDING_ZONE_NAMES = (
    "observed_K", "modeled_current_K", "idle_K", "gain", "memory", "sigma",
    "target_low_K", "target_high_K", "outdoor_K", "area_share_within_ahu",
    "previous_air", "previous_intercept", "previous_valve", "previous_command_valid",
    "focal_ahu",
)
FOCAL_ZONE_NAMES = (
    "observed_K", "current_K", "idle_K", "gain", "memory", "sigma",
    "target_low_K", "target_high_K", "comfort_low_K", "comfort_high_K",
    "rollout_low_K", "rollout_high_K", "vacant_inferred", "area_weight",
    "demand", "lower_demand", "safe_margin_K",
    "candidate_air", "candidate_valve", "candidate_damper",
    "next_K_c0", "free_next_K_c0", "net_heat_kw_c0", "reheat_kw_c0", "supply_K_c0",
    "next_K_c1", "free_next_K_c1", "net_heat_kw_c1", "reheat_kw_c1", "supply_K_c1",
)
CANDIDATE_NAMES = (
    "run", "sat_K", "recirc", "peak", "return_K", "outside_K",
    "w_elec0", "w_gas0", "forecast_occupied_step0",
    "fan_kw_c0", "chill_kw_c0", "pump_kw_c0", "heat_kw_c0",
    "operating_proxy_c0", "comfort_proxy_c0", "step_score_c0",
    "fan_kw_c1", "chill_kw_c1", "pump_kw_c1", "heat_kw_c1",
    "operating_proxy_c1", "comfort_proxy_c1", "step_score_c1",
)
FEATURE_SCHEMA = dict(global_feature_names=list(GLOBAL_NAMES),
                      building_zone_feature_names=list(BUILDING_ZONE_NAMES),
                      focal_zone_feature_names=list(FOCAL_ZONE_NAMES),
                      candidate_feature_names=list(CANDIDATE_NAMES))

def checked(x, message):
    if not x:
        raise ValueError(message)

def finite_value(value):
    """Missing scalar flag. No interpolation from future observations."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 0., 0.
    return (x, 1.) if math.isfinite(x) else (0., 0.)

def vector(a, names):
    checked(set(a) == set(names), "feature schema changed")
    result = np.asarray([a[k] for k in names], dtype=float)
    checked(result.shape == (len(names),) and np.isfinite(result).all(), "nonfinite feature")
    return result.tolist()

def room_matrix(a, names, n):
    checked(set(a) == set(names) and n > 0, "room schema changed")
    x = np.column_stack([np.broadcast_to(np.asarray(a[k], dtype=float), (n,)) for k in names])
    checked(x.shape == (n, len(names)) and np.isfinite(x).all(), "invalid room feature")
    return x.tolist()

def validate_features(row):
    """Only these four arrays enter the learner; metadata/outcomes are never features."""
    for key, names in FEATURE_SCHEMA.items():
        checked(row[key] == names, f"{key} mismatch")
    for key, shape in (("global_features", (len(GLOBAL_NAMES),)),
                       ("candidate_features", (len(CANDIDATE_NAMES),)),
                       ("building_zone_features", (row["building_zone_count"], len(BUILDING_ZONE_NAMES))),
                       ("focal_zone_features", (row["focal_zone_count"], len(FOCAL_ZONE_NAMES)))):
        a = np.asarray(row[key], dtype=float)
        checked(a.shape == shape and np.isfinite(a).all(), f"bad {key}")
    m = np.asarray(row["building_zone_features"])[:, BUILDING_ZONE_NAMES.index("focal_ahu")]
    checked(set(m).issubset({0., 1.}) and int(m.sum()) == row["focal_zone_count"], "focal mask mismatch")

def measured_parts(trace):
    vals = np.array([[r["parts"][name] for name in COMPONENTS] for r in trace], dtype=float)
    checked(vals.shape == (len(trace), 3) and np.isfinite(vals).all(), "invalid actual measured loss")
    return vals

def measured_labels(trace, t, expected_end):
    """Absolute loss, immediate step t and tail t+1..endpoint-1 (exclusive index)."""
    checked(len(trace) == expected_end and 0 <= t < expected_end, "truncated trajectory")
    x = measured_parts(trace)
    c = x[t]
    out = {"immediate": c.tolist(), "normalizer": {}}
    for key, n in (("10", t + 10), ("48", t + 48), ("end", expected_end)):
        if n > expected_end:
            out[f"tail_{key}"] = out[f"total_{key}"] = None
            out[f"horizon_steps_{key}"] = None
            out["normalizer"][key] = None
            continue
        tail = np.array([math.fsum(x[t+1:n, k]) for k in range(3)])
        total = np.array([math.fsum(x[t:n,k]) for k in range(3)])
        checked(np.allclose(c + tail, total, atol=1e-12, rtol=1e-12),
                "Bellman sum mismatch")
        out[f"tail_{key}"] = tail.tolist()
        out[f"total_{key}"] = total.tolist()
        out[f"horizon_steps_{key}"] = n-t
        out["normalizer"][key] = float(sum(total))
    return out

def suffix_labels(trace):
    """One reverse pass for dense factual labels at a common fixed endpoint."""
    x = measured_parts(trace)
    n = len(x)
    suffix = np.zeros((n+1, 3))
    for t in range(n-1, -1, -1):
        suffix[t] = x[t] + suffix[t+1]
    checked(np.allclose(suffix[:-1], x + suffix[1:], rtol=1e-12, atol=1e-12), "Bellman recurrence mismatch")
    def row(t):
        result = {"immediate": x[t].tolist(), "normalizer": {}}
        for key, end in (("10", t+10), ("48", t+48), ("end", n)):
            if end > n:
                result[f"tail_{key}"] = result[f"total_{key}"] = result[f"horizon_steps_{key}"] = None
                result["normalizer"][key] = None
                continue
            tail = suffix[t+1] - suffix[end]
            total = suffix[t] - suffix[end]
            exact = np.array([math.fsum(x[t:end, k]) for k in range(3)])
            checked(np.allclose(total, exact, atol=1e-12, rtol=1e-12), "suffix sum mismatch")
            checked(np.allclose(x[t] + tail, total, atol=1e-12, rtol=1e-12), "Bellman label mismatch")
            result[f"tail_{key}"] = tail.tolist()
            result[f"total_{key}"] = total.tolist()
            result[f"horizon_steps_{key}"] = end-t
            result["normalizer"][key] = float(sum(total))
        return result
    return row
