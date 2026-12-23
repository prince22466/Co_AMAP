"""Sample normal V68 supply-temperature alternatives; offline Linux simulator only.

No reward, future weather or true room occupancy reaches the action hook. A
POSIX fork clones the entire simulator/policy at the single decision of interest.
No collector code is imported by the submission.
"""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import struct
import sys
import tempfile
import time
import traceback

import numpy as np


NOTEBOOK = "submission-nb - Version 68.ipynb"
V68_SHA256 = "88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e"
COMPONENTS = ("energy", "carbon", "comfort", "electric_kwh", "gas_kwh", "cold", "hot")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(value):
    """Include observation names, dtype, shape and values in parity checks."""
    h = hashlib.sha256()
    if isinstance(value, dict):
        for key in sorted(value):
            h.update(key.encode() + b"\0" + digest(value[key]).encode())
    else:
        arr = np.asarray(value)
        h.update(arr.dtype.str.encode() + str(arr.shape).encode() + arr.tobytes())
    return h.hexdigest()


def alternative(d, sample):
    """Like the source cooling panel: nearest different finite SAT; alternate direction."""
    inc = int(d["best_idx"])
    if (d["forecast_risk"] or not np.isfinite(d["costs"][inc])
            or np.min(d["demand"]) >= -0.02 or np.max(d["demand"]) > 0.02):
        return None  # normal, pure cooling only
    sat = d["sat0"]
    eligible = [int(i) for i in np.flatnonzero(np.isfinite(d["costs"]))
                if d["labels"][i].startswith("sat_") and abs(sat[i] - sat[inc]) > 1e-6]
    below = [i for i in eligible if sat[i] < sat[inc]]
    above = [i for i in eligible if sat[i] > sat[inc]]
    options = (below or above) if sample % 2 == 0 else (above or below)
    return min(options, key=lambda i: (abs(sat[i] - sat[inc]), d["costs"][i], i)) if options else None


def features(d, inc, alt):
    """Seven decision-time features in the same order/units as the frozen pilot."""
    outside, ret = float(d["outside"]), float(d["returning"])
    sat, rec, air = d["sat0"], d["recirc0"], d["air0"]
    def supply(j):
        return min(sat[j], rec[j] * ret + (1 - rec[j]) * outside)
    x = [(outside - 290) / 10, (d["real_high"] - np.max(d["current"])) / 2,
         np.mean(d["idle"] - d["current"]) / 0.1, np.log1p(-np.min(d["demand"])) / 0.7,
         (sat[alt] - sat[inc]) / 3, (supply(alt) - supply(inc)) / 3,
         np.log(max(.1, np.sum(air[alt])) / max(.1, np.sum(air[inc]))) / .5]
    check(np.all(np.isfinite(x)), "nonfinite decision feature")
    return np.clip(x, -8, 8).tolist()


def rowsum(rows):
    return np.array([math.fsum(r["parts"][k] for r in rows) for k in COMPONENTS])


def label(base, changed, n):
    check(0 < n <= min(len(base), len(changed)), "truncated paired horizon")
    b = rowsum(base[:n])
    a = rowsum(changed[:n])
    denom = sum(b[:3])
    check(denom > 1e-12, "near-zero incumbent normalization")
    return ((a[:3] - b[:3]) / denom).tolist(), {
        "n": n, "incumbent": b.tolist(), "challenger": a.tolist(),
        "delta": (a-b).tolist(), "relative_to_incumbent_total": denom,
    }


def verified_opening(base):
    """First occupied tick on a later simulation date after 1h of measured vacancy."""
    day0 = base[0]["date"]
    for i, row in enumerate(base):
        if row["date"] > day0 and row["occupied"]:
            # Do not silently substitute a lunchtime return if the first
            # later-day occupied observation lacked the overnight vacancy.
            vacancy = i >= 12 and not any(p["occupied"] for p in base[i-12:i])
            return i if vacancy and len(base) >= i + 12 else None
    return None


def safety_window(trace):
    """Diagnostics from logged simulator truth; never candidate features or pseudo-labels."""
    return dict(n=len(trace), occupied_room_steps=sum(v["occupied"] for v in trace),
                cold_room_steps=sum(v["parts"]["cold"] for v in trace),
                hot_room_steps=sum(v["parts"]["hot"] for v in trace),
                worst_cold_K=max(v["extreme_K"][0] for v in trace),
                worst_hot_K=max(v["extreme_K"][1] for v in trace))


def make_policies(nb, work, load_controller):
    check(hashlib.sha256(nb.read_bytes()).hexdigest() == V68_SHA256, "V68 notebook pin mismatch")
    doc = json.loads(nb.read_text(encoding="utf-8"))
    cells = [c for c in doc["cells"] if c.get("cell_type") == "code" and
             "class TransferPolicy(" in "".join(c["source"])]
    check(len(cells) == 1, "unexpected policy notebook layout")
    source = "".join(cells[0]["source"])
    anchor = "        label = labels[best_idx]\n"
    check(source.count(anchor) == 1, "ambiguous candidate selection hook")
    cells[0]["source"] = source.replace(
        anchor, "        best_idx = self._value_probe(locals())\n" + anchor).splitlines(keepends=True)
    instrumented = work / "hook.ipynb"
    instrumented.write_text(json.dumps(doc), encoding="utf-8")
    return load_controller(68, path=instrumented), load_controller(68, path=nb)


def make_config(path, start, seed):
    content, n = re.subn(r"(?m)^start_timestamp = '[^']+'", f"start_timestamp = '{start}'",
                         path.read_text(encoding="utf-8"))
    check(n == 1, "start_timestamp binding missing/ambiguous")
    content, n = re.subn(r"(?m)^StochasticConvectionSimulator.seed = [0-9]+$",
                         f"StochasticConvectionSimulator.seed = {seed+1}", content)
    check(n == 1 and "randomized_occupancy/RandomizedArrivalDepartureOccupancy:" in content,
          "unsupported RNG configuration")
    return content + f"\nrandomized_occupancy/RandomizedArrivalDepartureOccupancy.seed = {seed}\n"


def wait_child(pid, timeout):
    """Bound a POSIX/native fork deadlock rather than wait indefinitely."""
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                return os.waitstatus_to_exitcode(status)
            time.sleep(0.05)
        raise TimeoutError("simulator branch timed out; discard this case")
    except BaseException:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
        raise


class Branches:
    def __init__(self, args, work):
        self.args = args
        self.work = work
        self.tick = -1
        self.last = -args.spacing
        self.samples = []
        self.child = None
        self.trace = []

    def hook(self, d):
        inc = int(d["best_idx"])
        a = self.args
        if (self.child or self.tick < a.warm or self.tick >= a.probe_steps
                or self.tick - self.last < a.spacing or len(self.samples) >= a.samples):
            return inc
        alt = alternative(d, len(self.samples))
        if alt is None:
            return inc
        self.last = self.tick
        self.samples.append(dict(tick=self.tick, ahu=int(d["self"]._cur_ahu_idx),
                                 incumbent=d["labels"][inc], challenger=d["labels"][alt],
                                 x=features(d, inc, alt)))
        from numba import _helperlib as rng
        streams = (rng.rnd_get_np_state_ptr, rng.rnd_get_py_state_ptr)
        py, numpy = random.getstate(), np.random.get_state()
        jit = [rng.rnd_get_state(ptr()) for ptr in streams]
        for kind, j in (("noop", inc), ("alt", alt)):
            pid = os.fork()
            if pid == 0:
                # Mark child BEFORE potentially throwing code: never unwind a child
                # through the parent's context managers / temporary directories.
                self.child = (self.tick, kind)
                self.trace = []
                random.setstate(py)
                np.random.set_state(numpy)
                for ptr, state in zip(streams, jit):
                    rng.rnd_set_state(ptr(), state)
                return j
            check(wait_child(pid, a.arm_timeout) == 0, f"{kind} fork failed at {self.tick}")
        return inc

    def trace_path(self, t, kind):
        return self.work / f"{t}-{kind}.json"

    def finish_child(self):
        if self.child:
            self.trace_path(*self.child).write_text(json.dumps(self.trace, allow_nan=False))
            os._exit(0)

    def build_outputs(self):
        a = self.args
        layout, weather = a.scenario.split("/")
        rows, evidence, noops = [], [], 0
        for sample in self.samples:
            t = sample["tick"]
            base = self.trace[t:]
            noop, alt = [json.loads(self.trace_path(t, k).read_text()) for k in ("noop", "alt")]
            check(noop == base and len(alt) == len(base), f"fork parity failed at {t}")
            check(all(b["occ_hash"] == c["occ_hash"] and b["end"] == c["end"]
                      for b, c in zip(base, alt)), f"exogenous path mismatch at {t}")
            if base[0]["action"] == alt[0]["action"]:
                noops += 1
                continue
            opening = verified_opening(base)
            row = dict(split=a.split, case=a.case, layout=layout, weather=weather,
                       date=a.start.split()[0], reset_at=a.start, load="cool-only", **sample)
            item = dict(tick=t, ahu=row["ahu"], actual_intervention_end=base[0]["end"],
                        actual_followthrough_end=base[-1]["end"],
                        matched_noop_steps=len(noop), components=list(COMPONENTS))
            for n in (10, 48):
                row[f"adv_{n}"], item[f"outcome_{n}"] = label(base, alt, n)
            row["cold_steps_delta_48"], row["hot_steps_delta_48"] = item["outcome_48"]["delta"][-2:]
            # Null means unknown: never label a holiday, or short replay, as an opening.
            item["next_opening"] = None
            if opening is not None:
                full, outcome = label(base, alt, len(base))
                row.update(adv_opening=full, opening_n_steps=len(base), opening_tick=opening)
                item["next_opening"] = {"opening_tick_end": base[opening]["end"],
                                        "adv_to_fixed_end": full, **outcome}
            if a.safety_details:
                # The fixed opening window is shared by the matched occupancy paths.
                checks = {}
                for name, trajectory in (("incumbent", base), ("challenger", alt)):
                    checks[name] = dict(full=safety_window(trajectory),
                                        opening_first_hour=(safety_window(trajectory[opening:opening+12])
                                                            if opening is not None else None))
                item["safety"] = checks
            rows.append(row)
            evidence.append(item)
        return rows, evidence, noops


def simulate(a, out, work, branches):
    from Co_Kaggle.g8.rl.common import simulator as sim
    data = sim.default_data_root()
    sys.path.insert(0, str(data))
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from importlib.metadata import version
    g8 = a.repo / "Co_Kaggle/g8"
    nb = g8 / "submissions" / NOTEBOOK
    # Import just the meter helper; p24.__init__ also imports the P24 policy.
    spec = importlib.util.spec_from_file_location("meter", g8 / "rl/p24/energy_meter.py")
    meter_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(meter_module)
    instrumented, original = make_policies(nb, work, sim.load_controller)
    check(a.scenario in sim.discover_scenarios(data), "not a shipped training scenario")
    src = data / "smart_buildings/training_scenarios" / a.scenario / "config.gin"
    cfg = work / "case.gin"
    cfg.write_text(make_config(src, a.start, a.seed), encoding="utf-8")
    np.random.seed(a.seed)
    random.seed(a.seed)
    with sim.simulator_working_directory(data):
        env = load_hybrid_environment(cfg)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0  # match pinned local evaluator
        actions = env.action_spec()
        meta = create_building_meta_data(env, src.parent)
        policy, pristine = instrumented(meta, actions), original(meta, actions)
        policy.actor._value_probe = branches.hook
        records = []
        native = env.get_reward_info_and_response
        def capture(*args, **kwargs):
            result = native(*args, **kwargs)
            records.append(result)
            return result
        env.get_reward_info_and_response = capture
        obs, _ = env.reset()
        records.clear()
        actual_start = env.building.current_timestamp.isoformat()
        check(env.building.current_timestamp.strftime("%Y-%m-%d %H:%M") == a.start, "reset date drift")
        for t in range(a.end_tick):
            branches.tick = t
            act = sim.validate_action(policy.get_action(obs), actions)
            if branches.child is None:
                check(digest(act) == digest(sim.validate_action(pristine.get_action(obs), actions)),
                      f"hook altered pristine action at {t}")
            obs, rew, done, truncated, _ = env.step(act)
            check(not (done or truncated) and len(records) == 1, "unexpected termination/reward count")
            info, response = records.pop()
            part = sim.weighted_losses(response.normalized_productivity_regret, response.normalized_energy_cost,
                                       response.normalized_carbon_emission, env.reward_function.weights)
            check(math.isclose(sum(part.values()), -float(rew), rel_tol=1e-7, abs_tol=1e-8), "loss != reward")
            meter = meter_module.SimulatorEnergy()
            meter.update(info)
            meters = meter.report()
            check(None not in (meters["electric_total"], meters["gas_boiler"]), "missing physical meter")
            occ = hashlib.sha256()
            cold = hot = occupied = 0
            worst_cold = worst_hot = 0.
            for name, z in sorted(info.zone_reward_infos.items()):
                occ.update(name.encode() + b"\0" + struct.pack("!d", z.average_occupancy))
                if z.average_occupancy > 0:
                    occupied += 1
                    cold += z.zone_air_temperature < z.heating_setpoint_temperature
                    hot += z.zone_air_temperature > z.cooling_setpoint_temperature
                    if a.safety_details:
                        vals = (z.zone_air_temperature, z.heating_setpoint_temperature, z.cooling_setpoint_temperature)
                        check(all(math.isfinite(x) for x in vals), "invalid occupied-room temperatures")
                        worst_cold = max(worst_cold, vals[1] - vals[0])
                        worst_hot = max(worst_hot, vals[0] - vals[2])
            part.update(electric_kwh=meters["electric_total"], gas_kwh=meters["gas_boiler"], cold=cold, hot=hot)
            branches.trace.append(dict(action=digest(act), obs=digest(obs), occ_hash=occ.hexdigest(),
                                       end=info.end_timestamp.ToJsonString(), occupied=occupied,
                                       date=env.building.current_timestamp.date().isoformat(), parts=part))
            if a.safety_details:
                branches.trace[-1]["extreme_K"] = [worst_cold, worst_hot]
        branches.finish_child()
        env.close()
    rows, evidence, noops = branches.build_outputs()
    receipt = dict(scenario=a.scenario, seed=a.seed, actual_start=actual_start, end_tick=a.end_tick,
                   warm=a.warm, spacing=a.spacing, probe_steps=a.probe_steps, max_samples=a.samples,
                   selected=len(branches.samples), emitted_noops=noops, pairs=len(rows),
                   collection_status="paired" if rows else "no distinct admissible first action",
                   notebook_sha256=V68_SHA256, config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),
                   versions={p:version(p) for p in ("numpy", "numba", "gin-config")}, rows=evidence)
    (out/"receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    (out/"pairs.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    print(f"{len(rows)} paired actions; {sum(e['next_opening'] is not None for e in evidence)} verified next-opening windows")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd(), help="repository root")
    p.add_argument("--scenario", required=True, help="shipped building/weather pair")
    p.add_argument("--case", required=True, help="unique experiment ID")
    p.add_argument("--split", required=True, choices=["train", "holdout"])
    p.add_argument("--start", required=True, help="reset date and time: YYYY-MM-DD HH:MM")
    p.add_argument("--end-tick", type=int, default=336, help="fixed end tick since reset (5m/tick)")
    p.add_argument("--probe-steps", type=int, default=96, help="generate candidates before this tick")
    p.add_argument("--warm", type=int, default=4)
    p.add_argument("--spacing", type=int, default=8)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=184271)
    p.add_argument("--safety-details", action="store_true", help="capture thermal extremes and opening-hour diagnostics")
    p.add_argument("--arm-timeout", type=int, default=1800, help="fail a stuck simulator arm after N seconds")
    p.add_argument("--out", type=Path, required=True, help="new directory outside the submission")
    a = p.parse_args()
    check(hasattr(os, "fork"), "Use a Linux CPU environment or WSL2 for paired collection.")
    datetime.strptime(a.start, "%Y-%m-%d %H:%M")
    check(0 <= a.warm < a.probe_steps and a.end_tick >= a.probe_steps + 47
          and a.spacing >= 1 and a.samples >= 1 and a.arm_timeout >= 1 and 0 <= a.seed < 2**32-1, "invalid collection limits")
    a.repo = a.repo.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(a.repo))
    with tempfile.TemporaryDirectory() as tmp:
        b = Branches(a, Path(tmp))
        try:
            simulate(a, out, Path(tmp), b)
        except BaseException:
            if b.child:
                traceback.print_exc()
                os._exit(2)
            raise


if __name__ == "__main__":
    main()
