"""Compare weekend or holiday recovery against V53 or an earlier V67 notebook.

From the repo root, run python -m Co_Kaggle.g8.submissions.compare_v67
with optional case names, e.g. fairbanks_oct phoenix_jul. For inferred holidays use
--holidays --baseline-notebook /path/to/earlier-v67.ipynb.
Use --floor-plan to compare V67 with and without early perimeter heating.
Use --layouts for a Sunday start under the same Fairbanks weather in four buildings.
"""

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from Co_Kaggle.g8.rl.common.simulator import (
    default_data_root, load_controller, simulator_working_directory, validate_action,
)


# Two original Sunday starts and four Friday evening stress tests. Each
# rollout ends at 20:00 Monday, including an hour after scheduled closing.
FAIRBANKS = "building_train_8/fairbanks_8"
PHOENIX = "building_train_1/phoenix_5"
WEEKENDS = {
    "fairbanks_sun": (FAIRBANKS, None, 38),
    "phoenix_sun": (PHOENIX, None, 38),
    "fairbanks_oct": (FAIRBANKS, "2023-10-20 18:00", 74),
    "phoenix_jul": (PHOENIX, "2023-07-14 18:00", 74),
    "fairbanks_jan": ("building_train_1/fairbanks_1", "2023-01-06 18:00", 74),
    "fairbanks_feb": (FAIRBANKS, "2023-02-03 18:00", 74),
}


# Only the simulator sees these dates. Include recovery through 20:00 the
# next day, with one additional run starting on the preceding workday.
HOLIDAYS = {
    "thanksgiving": (FAIRBANKS, "2023-11-23 00:00", 44),
    "thanksgiving_prior_workday": (FAIRBANKS, "2023-11-22 06:00", 62),
    "christmas": (FAIRBANKS, "2023-12-25 00:00", 44),
    "october_holiday": (FAIRBANKS, "2023-10-09 00:00", 44),
    "independence_day": (PHOENIX, "2023-07-04 00:00", 44),
    "january_holiday": (PHOENIX, "2023-01-16 00:00", 44),
}


LAYOUTS = {
    f"layout_{i}": (f"building_train_{i}/fairbanks_{i}", "2023-02-05 06:00", 38)
    for i in (2, 4, 5, 7)
}


def rollout(version, scenario, start, hours, notebook=None, *, report_exposure=False, floor_plan=False):
    root = default_data_root()
    directory = root / "smart_buildings" / "training_scenarios" / scenario
    notebook = notebook or Path(__file__).with_name(f"submission-nb - Version {version}.ipynb")
    factory = load_controller(version, path=notebook)
    with simulator_working_directory(root), TemporaryDirectory() as tmp:
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

        config = directory / "config.gin"
        if start:
            source, count = re.subn(
                r"(?m)^start_timestamp = .*", f"start_timestamp = '{start}'",
                config.read_text(encoding="utf-8"),
            )
            if count != 1:
                raise ValueError(f"Expected one start timestamp in {config}")
            config = Path(tmp) / "config.gin"
            config.write_text(source, encoding="utf-8")

        env = load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0  # Mirror evaluate.py.
        spec = env.action_spec()
        meta = create_building_meta_data(env, directory)
        policy = factory(meta, spec)
        if floor_plan:
            policy.actor.floor_plan_recovery = True
        obs, _ = env.reset()
        losses, people = [], []
        occupancy = meta["observation_field_names"].index("num_occupants")
        if report_exposure:
            # Match the controller's AHU order, which can differ from VAV numbering.
            indices = [zone["temperature"] for unit in policy.baseline.ahus for zone in unit["zones"]]
            initial = obs[indices].copy()
        for step in range(hours * 12):
            if report_exposure and step == 48:
                exposure = policy.actor.wall_exposure
                drop = initial - obs[indices]
                if exposure is not None and np.ptp(exposure) > 0 and np.ptp(drop) > 0:
                    print(f"{scenario}  exposure vs 4h temperature drop r={np.corrcoef(exposure, drop)[0, 1]:.3f}")
            people.append(obs[occupancy])
            action = validate_action(policy.get_action(obs), spec)
            obs, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated or not np.isfinite(reward):
                raise RuntimeError(f"Unexpected simulation result for {scenario}")
            losses.append(-float(reward))
        return np.array(losses), people


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--layouts", action="store_true", help="Compare layouts in Fairbanks")
    group.add_argument("--holidays", action="store_true", help="Run the holiday scenarios")
    reference_group = parser.add_mutually_exclusive_group()
    reference_group.add_argument("--floor-plan", action="store_true",
                                 help="Compare default V67 with its floor-plan experiment")
    reference_group.add_argument("--baseline-notebook", type=Path, help="Local copy of the earlier V67")
    parser.add_argument("cases", nargs="*", help=", ".join([*WEEKENDS, *HOLIDAYS, *LAYOUTS]))
    args = parser.parse_args()
    scenarios = LAYOUTS if args.layouts else HOLIDAYS if args.holidays else WEEKENDS
    cases = args.cases or list(scenarios)
    if set(cases) - scenarios.keys():
        parser.error(f"Choose from {', '.join(scenarios)}")
    reference = 67 if args.baseline_notebook or args.floor_plan else 53
    trial_name = "V67+floor" if args.floor_plan else "V67"
    totals = np.zeros(2)
    for case in cases:
        base, people = rollout(reference, *scenarios[case], notebook=args.baseline_notebook)
        trial, trial_people = rollout(
            67, *scenarios[case], report_exposure=args.layouts, floor_plan=args.floor_plan,
        )
        np.testing.assert_array_equal(people, trial_people)
        totals += [base.sum(), trial.sum()]
        print(f"{case}  steps={len(base)}  baseline={base.mean():.8f}  {trial_name}={trial.mean():.8f}", flush=True)
    if totals[0] > 0:
        print(f"Change in loss across all tested steps {totals[1] / totals[0] - 1:+.3%}")


if __name__ == "__main__":
    main()
