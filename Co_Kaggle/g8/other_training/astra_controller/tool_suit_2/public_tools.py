"""Public-only adjunct to tool_suit_1. No actuator writes or evaluator access."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key}")
        out[key] = value
    return out


def load(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=_object,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"invalid {x}")))


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


class PublicArchive:
    """Fixed decision-time view of agent_io. Explicit historical steps for replay only."""
    def __init__(self, path, archive_step=None):
        self.path = Path(path)
        self.contract = load(self.path / "contract.json")
        if self.contract.get("reward_feedback", False) is not False:
            raise ValueError("tool_suit_2 requires a loss-blind public archive")
        self.run_id = self.contract["run_id"]
        index = load(self.path / "history_index.json")
        if index["run_id"] != self.run_id:
            raise ValueError("foreign history index")
        self.released = index["completed_steps"]
        if type(self.released) is not int or not 0 <= self.released <= self.contract["planned_steps"]:
            raise ValueError("bad release boundary")
        self.step = self.released if archive_step is None else archive_step
        if type(self.step) is not int or not 0 <= self.step <= self.released or self.step >= self.contract["planned_steps"]:
            raise ValueError("no released decision at this step")
        self.current = self.read(self.step)
        if self.step > 0:
            previous = self.transition(self.step-1)
            if previous["applied_native"] != self.current.get("previous_action"):
                raise ValueError("previous action disagrees with committed history")
        self.mode = "live" if archive_step is None else "archived_public_replay"

    def read(self, step):
        if type(step) is not int or not 0 <= step <= self.step:
            raise ValueError("reading outside decision-time release boundary")
        raw = load(self.path / "readings" / f"{step:05d}.json")
        if raw["run_id"] != self.run_id or raw["step"] != step:
            raise ValueError("foreign reading")
        if raw["history"]["completed_steps"] != step:
            raise ValueError("inconsistent historical boundary")
        allowed = ("run_id", "step", "request_id", "readings_native", "clock", "previous_action")
        # Strip all extra fields, including research-only reward feedback.
        obj = {k: raw[k] for k in allowed}
        if len(obj["readings_native"]) != len(self.contract["observations"]):
            raise ValueError("wrong reading length")
        return obj

    def transition(self, step):
        if type(step) is not int or not 0 <= step < self.step:
            raise ValueError("transition not completed at decision time")
        h = load(self.path / "history" / f"{step:05d}.json")
        if h["run_id"] != self.run_id or h["step"] != step:
            raise ValueError("foreign transition")
        r = self.read(step)
        if h["request_id"] != r["request_id"]:
            raise ValueError("history/request mismatch")
        return {k: h[k] for k in ("run_id", "step", "request_id", "applied_native")}

    def packets(self, history_steps):
        if type(history_steps) is not int or not 1 <= history_steps <= 2880:
            raise ValueError("history_steps must be 1..2880 (10 days)")
        return [self.read(i) for i in range(max(0, self.step-history_steps), self.step+1)]


class Registry:
    """Registry names are device:command, never lexical room indexing."""
    def __init__(self, contract):
        self.axes = contract["actions"]
        self.rows = {}
        for kind in ("continuous", "discrete"):
            for i, row in enumerate(self.axes[kind]):
                if row["index"] != i:
                    raise ValueError("action index/order mismatch")
                name = row["device"]+":"+row["command"]
                if name in self.rows:
                    raise ValueError("duplicate command name")
                self.rows[name] = (kind, i, row)

    def convert(self, action):
        """Return the requested gateway vector and its exact float32 roundtrip."""
        if set(action) != {"continuous_native", "discrete"}:
            raise ValueError("base must be a complete native command vector")
        c, d = action["continuous_native"], action["discrete"]
        if not isinstance(c, list) or not isinstance(d, list) or len(c) != len(self.axes["continuous"]) or len(d) != len(self.axes["discrete"]):
            raise ValueError("wrong base action shape")
        if any(type(x) is not int or x not in (0, 1) for x in d):
            raise ValueError("binary command must be integer 0 or 1")
        norm, effective = [], []
        for x, row in zip(c, self.axes["continuous"]):
            lo, hi = row["min_native_value"], row["max_native_value"]
            a, b = row["min_normalized_value"], row["max_normalized_value"]
            if not number(x) or not lo <= x <= hi:
                raise ValueError(f"native command outside bounds: {row['device']}:{row['command']}")
            y = a + (x-lo)/(hi-lo)*(b-a)
            if not -1 <= y <= 1:
                raise ValueError("normalization outside gateway bounds")
            y = float(np.float32(y))
            norm.append(y)
            effective.append(lo + (y-a)/(b-a)*(hi-lo))
        return {"continuous_action": norm, "discrete_action": list(d)}, {"continuous_native": effective, "discrete": list(d)}

    def named(self, action):
        return {key: action["continuous_native" if kind == "continuous" else "discrete"][i]
                for key, (kind, i, _) in self.rows.items()}

    def compile(self, request, intents, base=None, comment=""):
        if base is not None and request["previous_action"] is not None and base != request["previous_action"]:
            raise ValueError("base differs from previous applied command")
        if base is None:
            base = request["previous_action"]
        if base is None:
            raise ValueError("cold start: supply an explicit complete base vector")
        base_norm, _ = self.convert(base)
        proposal = {"continuous_native": list(base["continuous_native"]), "discrete": list(base["discrete"])}
        if not isinstance(intents, list):
            raise ValueError("intents must be an array")
        if type(comment) is not str or len(comment) > 500:
            raise ValueError("comment must be text of at most 500 characters")
        seen = set()
        changes = []
        for item in intents:
            if type(item) is not dict or set(item) != {"name", "unit", "op", "value"}:
                raise ValueError("intent must have name, unit, op, value only")
            name = item["name"]
            if not isinstance(name, str) or name not in self.rows or name in seen:
                raise ValueError(f"unknown or duplicate command {name!r}")
            seen.add(name)
            kind, i, row = self.rows[name]
            if item["unit"] != row["unit"] or item["op"] not in ("set", "add"):
                raise ValueError(f"wrong unit/operation for {name}")
            key = "continuous_native" if kind == "continuous" else "discrete"
            old, value = proposal[key][i], item["value"]
            if kind == "discrete":
                if item["op"] != "set" or type(value) is not int or value not in (0, 1):
                    raise ValueError(f"binary requires set with integer 0 or 1: {name}")
                new = value
            else:
                if not number(value):
                    raise ValueError(f"nonfinite or invalid value: {name}")
                new = old + value if item["op"] == "add" else value
            proposal[key][i] = new
            changes.append({"name": name, "unit": row["unit"], "old": old, "requested": new})
        norm, roundtrip = self.convert(proposal)
        named_roundtrip = self.named(roundtrip)
        for change in changes:
            name = change["name"]
            kind, i, _ = self.rows[name]
            key = "continuous_action" if kind == "continuous" else "discrete_action"
            same_wire = norm[key][i] == base_norm[key][i]
            if change["requested"] != change["old"] and same_wire:
                raise ValueError(f"intent has no effect after gateway quantization: {name}")
            change["gateway_roundtrip_native"] = named_roundtrip[name]
            change["wire_changed"] = not same_wire
        # Verify that no unmentioned wire slot changes.
        for name, (kind, i, _) in self.rows.items():
            key = "continuous_action" if kind == "continuous" else "discrete_action"
            if name not in seen and norm[key][i] != base_norm[key][i]:
                raise AssertionError(f"unmentioned command changed: {name}")
        reply = {k: request[k] for k in ("run_id", "step", "request_id")}
        reply.update(proposal)
        if comment:
            reply["comment"] = comment
        return {"reply": reply, "wire_preview": norm, "gateway_roundtrip_native": roundtrip,
                "intent_preview": changes, "note": "No submission. Gateway roundtrip is not the subsequent physical actuator readback."}
