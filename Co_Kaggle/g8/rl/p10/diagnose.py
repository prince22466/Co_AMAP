"""Reproduce the delay diagnosis from P9's public observations and commands."""

import numpy as np

from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root
from ..p9.checkpoint import load_policy
from .evaluate import manifest


class Trace:
    def __init__(self):
        self.policy = load_policy()
        self.temperatures = []
        self.dampers = []

    def apply(self, baseline, obs, nominal):
        action = self.policy.apply(baseline, obs, nominal)
        zones = [z for unit in baseline.ahus for z in unit["zones"]]
        self.temperatures.append([baseline._read_zone(obs, z, baseline.comfort)["temperature_k"]
                                  for z in zones])
        commands = action["continuous_action"]
        self.dampers.append([(float(commands[z["damper"]]) + 1.) / 2 for z in zones])
        return action


def fit(temperatures, inputs, lag):
    """Regress the change in each returned temperature on trend and input change."""
    # temperatures[i] precedes command i+1. Shift to the returned observation.
    dt = np.diff(temperatures[1:], axis=0)
    df = np.diff(inputs, axis=0)
    # Differences ending at steps 299..439 of the first occupied day.
    index = np.arange(297, 438)
    for zone in range(dt.shape[1]):
        x = np.column_stack((dt[index - 1, zone], df[index - lag, zone], np.ones(len(index))))
        y = dt[index, zone]
        coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
        yield coefficients, y - x @ coefficients


def lag_errors(temperatures, dampers):
    """Pool residuals over the same zones and steps at each candidate lag."""
    for lag in (0, 1, 2):
        residuals = [error for _, error in fit(temperatures, np.maximum(0.10, dampers[:-1]), lag)]
        yield lag, float(np.sqrt(np.mean(np.square(residuals))))


def main():
    name = "building_train_1/phoenix_5"
    case = next(row for row in manifest() if row["scenario"] == name)
    trace = Trace()
    rollout_residual((default_data_root(), name, 440, case["seed"], trace))
    temperatures = np.asarray(trace.temperatures)
    dampers = np.asarray(trace.dampers)
    print("step  input_K  damper  returned_K  following_K  (zone 33)")
    for i in range(296, 304):
        print(f"{i+1:4}  {temperatures[i, 32]:7.2f}  {dampers[i, 32]:6.3f}  "
              f"{temperatures[i+1, 32]:10.2f}  {temperatures[i+2, 32]:11.2f}")
    for lag, error in lag_errors(temperatures, dampers):
        print(f"Command lag {lag}  temperature-change RMSE {error:.5f} K")
    # Retrospective cooling power proxy for this interval with no reheat.
    # Use the measured end temperature only here, never for a live decision.
    power = 0.7635 * np.maximum(0.10, dampers[:-2]) * (285 - temperatures[2:])
    coefficients = np.array([beta for beta, _ in fit(temperatures, power, 1)])
    print(f"Median trend coefficient {np.median(coefficients[:, 0]):.4f}")
    print("Gain percentiles (10, 50, 90) K/kW", np.percentile(coefficients[:, 1], [10, 50, 90]))


if __name__ == "__main__":
    main()
