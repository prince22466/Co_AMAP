"""Model-facing causal observation, physical command and strict validation."""
import json
import math
import os
from pathlib import Path
import numpy as np


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def numeric(value):
    if type(value) not in (float,int):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def jsonable(value):
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, set):
        return [jsonable(x) for x in sorted(value, key=str)]
    if isinstance(value, (tuple, list)):
        return [jsonable(x) for x in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def action_semantics(field):
    rules = (
        ("supervisor_run_command", "binary", "0 off, 1 on"),
        ("supply_air_temperature_setpoint", "K", "AHU cooling target; does not actively heat mixed air"),
        ("supply_air_static_pressure_setpoint", "Pa", "fan pressure; running minimum enforced by simulator"),
        ("recirculation_percentage_command", "fraction", "return-air fraction; simulator caps effective recirculation"),
        ("supply_water_temperature_setpoint", "K", "hot-water supply/tank temperature target"),
        ("differential_pressure_setpoint", "bar", "hot-water circulation pump pressure"),
        ("supply_air_damper_percentage_command", "fraction", "zone airflow share; simulator enforces damper floor"),
        ("reheat_valve_percentage_command", "fraction", "zone hot-water valve opening"),
    )
    for suffix,unit,effect in rules:
        if field.endswith(suffix): return {"unit":unit,"effect":effect}
    return {"unit":"native simulator unit","effect":"see exact field name; do not infer an undocumented unit"}


def observation_semantics(field):
    if field == "num_occupants":
        return {"unit":"people","meaning":"building-wide count; not room-level occupancy"}
    if field in ("comfort_mode_now","comfort_mode_soon"):
        return {"unit":"flag","meaning":"scheduled comfort active now / in one hour, not observed occupancy"}
    if field.startswith(("hod_","dow_")):
        return {"unit":"dimensionless","meaning":"cyclic time feature; phase index 000 is fundamental"}
    for keyword,unit,meaning in (
        ("temperature","K","actual temperature sensor or commanded target as named"),
        ("static_pressure","Pa","air-side pressure sensor or target"),
        ("differential_pressure","bar","water-side pressure sensor or target"),
        ("flowrate","m³/s","air flow sensor or target"),
        ("percentage","fraction","position, speed or recirculation fraction as named"),
        ("request_count","count","equipment request count, not number of people"),
        ("run_command","flag","observed run command, not necessarily actual equipment status"),
        ("run_status","flag","observed run status"),
    ):
        if keyword in field: return {"unit":unit,"meaning":meaning}
    return {"unit":"native simulator unit","meaning":"read original field name"}


def response_schema(contract):
    """Machine-readable format guidance. Strict Python validation remains authoritative."""
    axes=contract["actions"]
    n=len(axes["continuous"]);m=len(axes["discrete"])
    return {"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object",
        "additionalProperties":False,
        "required":["run_id","step","request_id","continuous_native","discrete"],
        "properties":{"run_id":{"type":"string","const":contract["run_id"]},
            "step":{"type":"integer","minimum":0,"maximum":contract["planned_steps"]-1},
            "request_id":{"type":"string","pattern":"^[a-f0-9]{32}$"},
            "comment":{"type":"string","maxLength":500,"description":"Optional brief decision explanation; never translated into an actuator command"},
            "continuous_native":{"type":"array","minItems":n,"maxItems":n,"items":False,
                "prefixItems":[{"type":"number","minimum":r["min_native_value"],
                                "maximum":r["max_native_value"]} for r in axes["continuous"]]},
            "discrete":{"type":"array","minItems":m,"maxItems":m,"items":{"type":"integer","enum":[0,1]}}}
    }


def readable_clock(raw, contract):
    """Only decode already-observed base sine/cosine; no absolute date or future."""
    by_id=dict(zip((r["id"] for r in contract["observations"]),np.asarray(raw,dtype=float)))
    values={}
    for label,period in (("hod",24),("dow",7)):
        sine,cosine=(by_id.get(f"{label}_{x}_000",float("nan")) for x in ("sin","cos"))
        if math.isfinite(sine) and math.isfinite(cosine) and math.hypot(sine,cosine)>0.5:
            values[label]=(math.atan2(sine,cosine)%(2*math.pi))*period/(2*math.pi)
        else: values[label]=None
    return {"hour_of_day":round(values["hod"],6)%24 if values["hod"] is not None else None,
            "weekday_monday_0":round(values["dow"])%7 if values["dow"] is not None else None}


def make_contract(meta, device_actions, observation_pairs, is_discrete, headcount_constant):
    """Use actual simulator action ordering, not guesses about devices or lengths.
    observation_pairs only labels the public observation fields, never queries values.
    """
    axes = {"continuous": [], "discrete": []}
    normalizers = meta["action_normalization_metadata"]
    for device, field in device_actions:
        device, field = str(device), str(field)
        kind = "discrete" if is_discrete(field) else "continuous"
        row = dict(index=len(axes[kind]), device=device, command=field, **action_semantics(field))
        if kind == "continuous":
            bounds = {k: float(v) for k, v in normalizers[field].items()}
            if not all(math.isfinite(x) for x in bounds.values()):
                raise ValueError(f"nonfinite bounds: {field}")
            if bounds["min_native_value"] >= bounds["max_native_value"] or bounds["min_normalized_value"] >= bounds["max_normalized_value"]:
                raise ValueError(f"bad bounds: {field}")
            row.update(bounds)
        else:
            row["allowed_values"] = [0, 1]
        axes[kind].append(row)
    for kind in axes:
        if len(axes[kind]) != meta[f"n_{kind}_action"]:
            raise ValueError("action layout mismatch")
    obs = []
    norm = meta["observation_normalization_metadata"]
    for field_id in meta["observation_field_names"]:
        if field_id in observation_pairs:
            device, name = map(str, observation_pairs[field_id])
            n = norm.get(name, {})
            mean = float(n.get("sample_mean", 0))
            std = float(n.get("sample_std", 1))
            row = {"id": field_id, "device": device, "measurement": name,
                   "mean": mean, "std": std, "transform": "sensor"}
        elif field_id == "num_occupants":
            row = {"id": field_id, "transform": "headcount",
                   "mean": float(headcount_constant), "std": float(headcount_constant + 1)}
        else:
            row = {"id": field_id, "transform": "auxiliary", "mean": 0., "std": 1.}
        row.update(observation_semantics(row.get("measurement",str(field_id))))
        obs.append(row)
    metadata_keys = ("ahu_zone_assignments", "num_floors",
                     "morning_start_hour", "evening_start_hour", "comfort_temp_window",
                     "eco_temp_window", "time_zone", "holidays")
    return jsonable({"protocol": 1, "step_simulated_seconds": 300, "full_episode_steps": 8640,
                     "observations": obs, "actions": axes,
                     "building": {k: meta[k] for k in metadata_keys if k in meta}})


def native_observation(obs, contract):
    raw = np.asarray(obs, dtype=float)
    rows = contract["observations"]
    if raw.shape != (len(rows),):
        raise ValueError("unexpected observation shape")
    native = []
    for row, x in zip(rows, raw):
        if not math.isfinite(x) or row["std"] <= 0:
            native.append(None)
        else:
            v = float(x * row["std"] + row["mean"])
            native.append(v if math.isfinite(v) else None)
    return native


def decode_reply(reply, contract, run_id, step, request_id):
    required = {"run_id", "step", "request_id", "continuous_native", "discrete"}
    if type(reply) != dict or not required <= set(reply) or set(reply) - required - {"comment"}:
        raise ValueError("wrong response schema")
    if "comment" in reply and (type(reply["comment"]) is not str or len(reply["comment"]) > 500):
        raise ValueError("comment must be text of at most 500 characters")
    if (reply["run_id"] != run_id or type(reply["step"]) is not int or reply["step"] != step or reply["request_id"] != request_id):
        raise ValueError("stale or foreign response")
    cont, disc = reply["continuous_native"], reply["discrete"]
    axes = contract["actions"]
    if type(cont) != list or len(cont) != len(axes["continuous"]):
        raise ValueError("wrong continuous length")
    if type(disc) != list or len(disc) != len(axes["discrete"]):
        raise ValueError("wrong discrete length")
    if any(type(x) is not int or x not in (0,1) for x in disc):
        raise ValueError("discrete must be integer 0 or 1")
    out = []
    for x, row in zip(cont, axes["continuous"]):
        lo, hi = row["min_native_value"], row["max_native_value"]
        a, b = row["min_normalized_value"], row["max_normalized_value"]
        if not numeric(x) or not lo <= x <= hi:
            raise ValueError(f"invalid native command at {row['index']}")
        v = a + (x-lo)/(hi-lo)*(b-a)
        if not -1 <= v <= 1:
            raise ValueError("normalization outside gateway bounds")
        out.append(v)
    return {"continuous_action": np.array(out, np.float32),
            "discrete_action": np.array(disc, np.int32)}


def encode_action(action, contract):
    values = []
    for x, row in zip(action["continuous_action"], contract["actions"]["continuous"]):
        lo, hi = row["min_native_value"], row["max_native_value"]
        a, b = row["min_normalized_value"], row["max_normalized_value"]
        values.append(lo + (float(x)-a)/(b-a)*(hi-lo))
    return {"continuous_native": values, "discrete": action["discrete_action"].tolist()}
