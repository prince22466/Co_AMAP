"""Reproduce the six-day heating ablations without changing the simulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root
from ..p10.checkpoint import load_policy as load_p10
from ..p10.evaluate import manifest
from ..p10.model import PredictiveActor
from .model import TankActor


class ResetOnly(TankActor):
    """Lower the setpoint while leaving all P10 flows unchanged."""

    dispatch = PredictiveActor.dispatch


class CappedOnly(TankActor):
    """Add reserve at capped coils without correcting part-load flows."""

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        air, intercept, valve = PredictiveActor.dispatch(
            self, unit, outside, current, demand, lower, low, high, continuous, discrete
        )
        if self.draw and demand.max() >= 0.15:
            capped = intercept >= air * self.DISCHARGE - 1e-8
            supply = min(305.0, 0.7 * current.mean() + 0.3 * outside)
            valve = np.where(capped, np.minimum(1.0, valve * (350 - supply) / 35), valve)
        return air, intercept, valve


class Trace:
    def __init__(self, policy):
        self.policy = policy
        self.heating = self.draws = 0
        self.samples = []
        self.step = 0

    def apply(self, baseline, obs, nominal):
        self.step += 1
        action = self.policy.apply(baseline, obs, nominal)
        if action["discrete_action"][baseline.water_run]:
            self.heating += 1
            command = float(action["continuous_action"][baseline.water_supply])
            self.draws += int(command == -1.0)
            if len(self.samples) < 10:
                tank = baseline._value(obs, baseline.fields["hws_supply_water_temperature_sensor"])
                self.samples.append((self.step, tank, 330 + 20 * command))
        return action


VARIANTS = {"p10": PredictiveActor, "reset": ResetOnly, "capped": CappedOnly, "p11": TankActor}


def run(job):
    case, variant = job
    trace = Trace(VARIANTS[variant](load_p10().parent))
    row = rollout_residual((default_data_root(), case["scenario"], 1728, case["seed"], trace))
    summary = dict(case, variant=variant, steps=row["steps"], mean_loss=row["mean_loss"],
                   **row["loss_components"], heating_steps=trace.heating, draw_steps=trace.draws)
    return summary, trace.samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cases = [case for case in manifest() if case["seed"] in (44, 64, 69)]
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(case, variant) for variant in VARIANTS for case in cases]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run, jobs))
    with (args.out / "ablation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary for summary, _ in results)
    with (args.out / "tank.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["seed", "variant", "step", "measured_K", "requested_K"])
        for summary, samples in results:
            for sample in samples:
                writer.writerow([summary["seed"], summary["variant"], *sample])


if __name__ == "__main__":
    main()
