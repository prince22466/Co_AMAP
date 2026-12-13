"""Paired pilot with physical simulator meter totals and occupied comfort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from multiprocessing import get_context
from pathlib import Path

from ..common.evaluation import save_json
from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root, load_controller
from ..p10.checkpoint import load_policy as v40
from ..p10.evaluate import fingerprint, manifest
from ..p12.evaluate import simulator_seeds, plant_mode
from .checkpoint import load_policy as p14


class Meter:
    def __init__(self):
        self.zones = {}
        self.metrics = dict(electric_kwh=0., gas_kwh=0., carbon_kg=0.,
                            occupied_person_degree_hours=0., worst_occupied_zone_k=0.)

    def update(self, info, response):
        sec = (info.end_timestamp.seconds - info.start_timestamp.seconds
               + (info.end_timestamp.nanos - info.start_timestamp.nanos) / 1e9)
        if sec <= 0:
            raise ValueError("Nonpositive simulator meter interval")
        electric = sum(a.blower_electrical_energy_rate + abs(a.air_conditioning_electrical_energy_rate)
                       for a in info.air_handler_reward_infos.values())
        gas = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
        electric += sum(b.pump_electrical_energy_rate for b in info.boiler_reward_infos.values())
        electric += sum(abs(h.pump_electrical_energy_rate) + abs(h.electricity_heating_energy_rate)
                        for h in info.heat_pump_reward_infos.values())
        self.metrics["electric_kwh"] += electric * sec / 3.6e6
        self.metrics["gas_kwh"] += gas * sec / 3.6e6
        self.metrics["carbon_kg"] += response.carbon_emitted
        for key, z in info.zone_reward_infos.items():
            if z.average_occupancy > 0:
                v = max(0., z.heating_setpoint_temperature - z.zone_air_temperature,
                        z.zone_air_temperature - z.cooling_setpoint_temperature)
                hours = v * z.average_occupancy * sec / 3600.
                pair = self.zones.setdefault(key, [0., 0.])
                pair[0] += hours
                pair[1] = max(pair[1], v)
                self.metrics["occupied_person_degree_hours"] += hours
                self.metrics["worst_occupied_zone_k"] = max(self.metrics["worst_occupied_zone_k"], v)


class Gateway:
    def __init__(self, path):
        self.factory = load_controller(23, path=path)
        self.baseline = None

    def apply(self, baseline, obs, nominal):
        if baseline is not self.baseline:
            self.baseline = baseline
            self.policy = self.factory(baseline.building_meta_data, baseline.action_spec)
        return self.policy.get_action(obs)


def episode(job):
    root, case, model, seed, steps, notebook, mode = job
    actor = v40() if model == "v40" else p14(horizon=12 if model == "p14" else 1)
    meter = Meter()
    with simulator_seeds(root, seed) as seeds, plant_mode(root, mode) as patched:
        result = rollout_residual((root, case["scenario"], steps, case["seed"], actor),
                                  compare_policy=Gateway(notebook) if model == "p14" else None,
                                  observe_reward=meter.update)
    if mode != "stock" and not patched:
        raise ValueError("Requested metering patch did not apply")
    if model == "p14" and not result["comparison_actions_match"]:
        raise ValueError("Notebook action differs")
    return dict(result, **meter.metrics, model=model, mode=mode, simulator_seeds=seeds,
                seed=case["seed"],
                coast=getattr(actor, "coast", 0), trim=getattr(actor, "trim", 0),
                dispatch_counts=getattr(actor, "decisions", {}),
                occupied_zones=len(meter.zones),
                nonzero_zone_exposure={k: v for k, v in sorted(meter.zones.items()) if v[1] > 0})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--notebook", type=Path, required=True)
    p.add_argument("--steps", type=int, default=864)
    p.add_argument("--seed", type=int, default=269411)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--case", required=True, action="append")
    p.add_argument("--mode", default="measured-meter", choices=("stock", "measured-meter"))
    args = p.parse_args()
    root = default_data_root()
    if args.out.exists() or args.out.resolve().is_relative_to(root) or not 1 <= args.steps <= 8640:
        p.error("Use a new report path outside the simulator inputs and valid number of steps")
    cases = [c for c in manifest() if c["scenario"] in args.case and c["source"] == "shipped"]
    if {c["scenario"] for c in cases} != set(args.case):
        p.error("Choose shipped scenario names")
    entries = [(c["scenario"], c["source"], c["seed"], root / "smart_buildings"
                / "training_scenarios" / c["scenario"] / "config.gin") for c in cases]
    here = Path(__file__).parent
    dependencies = [args.notebook, *(here / f for f in ("model.py", "checkpoint.py", "evaluate.py")),
                    here.parent / "common" / "residual_rollout.py"]
    def receipt():
        return dict(fingerprint(root, entries), p14_sha256={
            f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in dependencies})
    inputs = receipt()
    jobs = [(root, case, model, args.seed, args.steps, args.notebook.resolve(), args.mode)
            for case in cases for model in ("v40", "greedy", "p14")]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(episode, jobs))
    if inputs != receipt():
        raise ValueError("Inputs changed during evaluation")
    save_json(args.out, dict(inputs=inputs, rows=rows))
