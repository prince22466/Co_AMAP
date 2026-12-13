"""One physical AHU intervention followed by unmodified V40 recovery."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from ..common.evaluation import save_json
from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root
from ..p10.checkpoint import load_policy as v40
from ..p10.evaluate import manifest
from ..p10.model import PredictiveActor
from ..p12.evaluate import simulator_seeds, plant_mode
from .evaluate import Meter
from .model import HorizonActor


class Pulse(HorizonActor):
    def __init__(self):
        self.trigger = None
        self.step = 0
        super().__init__(v40().parent)

    def apply(self, baseline, obs, nominal):
        self.step += 1
        return super().apply(baseline, obs, nominal)

    def dispatch(self, *args):
        if self.trigger is not None:
            return PredictiveActor.dispatch(self, *args)
        result = super().dispatch(*args)
        if self.coast + self.trim:
            self.trigger = self.step
        return result


def episode(job):
    case, seed, steps, intervene = job
    root = default_data_root()
    actor = Pulse() if intervene else v40()
    trace = []

    def observe(info, response):
        meter = Meter()
        meter.update(info, response)
        trace.append((meter.metrics, {k: z.air_flow_rate for k, z in info.zone_reward_infos.items()}))

    with simulator_seeds(root, seed), plant_mode(root, "measured-meter") as patched:
        rollout_residual((root, case["scenario"], steps, case["seed"], actor), observe_reward=observe)
    if not patched:
        raise ValueError("Measured meter not exercised")
    event = None
    if intervene and actor.trigger is not None:
        event = {"step": actor.trigger, "predicted_net_kwh": actor.forecast / 12.,
                 "horizon": actor.horizon}
    return trace, event


def compare(scenario, base, trial):
    before, _ = base
    after, event = trial
    if event is None:
        if before != after:
            raise ValueError("Unexpected divergence without intervention")
        return {"scenario": scenario, "trigger": None}
    start = event["step"] - 1
    stop = start + event["horizon"]
    if before[:start] != after[:start] or stop > len(after) or len(before) != len(after):
        raise ValueError("Unpaired initial trajectory or truncated recovery")

    def saved(n, key):
        return sum(before[i][0][key] - after[i][0][key] for i in range(start, start + n))

    prior, changed = before[start][1], after[start][1]
    if prior.keys() != changed.keys():
        raise ValueError("Mismatched room IDs")
    return dict(scenario=scenario, **event,
                min_first_room_flow_change_m3_s=min(changed[k] - prior[k] for k in prior),
                first_electric_kwh_saved=saved(1, "electric_kwh"),
                net_electric_kwh_saved=saved(stop - start, "electric_kwh"),
                net_gas_kwh_saved=saved(stop - start, "gas_kwh"),
                net_carbon_kg_saved=saved(stop - start, "carbon_kg"),
                net_person_degree_hours_saved=saved(stop - start, "occupied_person_degree_hours"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=576)
    p.add_argument("--seed", type=int, default=269411)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--case", required=True, action="append")
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(default_data_root()) or not 1 <= args.steps <= 8640:
        p.error("Use a new report path outside the simulator inputs and valid number of steps")
    cases = [c for c in manifest() if c["scenario"] in args.case and c["source"] == "shipped"]
    if {c["scenario"] for c in cases} != set(args.case):
        p.error("Choose shipped scenario names")
    jobs = [(case, args.seed, args.steps, action) for case in cases for action in (False, True)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(episode, jobs))
    rows = [compare(c["scenario"], *results[2*i:2*i+2]) for i, c in enumerate(cases)]
    save_json(args.out, dict(mode="measured-meter", seed=args.seed, steps=args.steps, rows=rows))
