"""Full-episode evaluation on shipped validation/test cases and generated buildings."""

import argparse
import ast
import hashlib
import json
import math
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

from ..evaluation import save_json, split_scenarios
from ..simulator import (
    LocalPolicy,
    default_data_root,
    discover_scenarios,
    simulator_working_directory,
    validate_action,
    verify_training_manifest,
)

HERE = Path(__file__).resolve().parent
G8 = HERE.parents[2]


def cases(work):
    root = default_data_root()
    shipped = discover_scenarios(root)
    verify_training_manifest(root, shipped)
    splits = split_scenarios(shipped)
    old = root / "smart_buildings/training_scenarios"
    paths = [old / name for name in splits["validation"] + splits["test"]]
    manifest = json.loads((HERE / "cases.json").read_text())
    for building, weather in manifest.items():
        paths.extend(work / building / strip for strip in weather)
    return paths


def panel_digest():
    digest = hashlib.sha256((HERE / "cases.json").read_bytes())
    for name in sorted(json.loads((HERE / "cases.json").read_text())):
        digest.update((HERE / f"{name}.yaml").read_bytes())
    return digest.hexdigest()


def prepare(work, only=None):
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_scenario_from_parts,
    )

    work.mkdir(parents=True, exist_ok=True)
    marker = work / "transfer-panel.sha256"
    marker.unlink(missing_ok=True)
    for building, strips in json.loads((HERE / "cases.json").read_text()).items():
        for strip in strips:
            if only is not None and work / building / strip != only:
                continue
            config = load_scenario_from_parts(
                str(HERE / f"{building}.yaml"), strip, str(work)
            )
            generate_scenario_from_config(config)
    if only is None:
        marker.write_text(panel_digest() + "\n")


def notebook_policy(version):
    path = G8 / "submissions" / f"submission-nb - Version {version}.ipynb"
    cells = [
        "".join(c["source"])
        for c in json.loads(path.read_text())["cells"]
        if c["cell_type"] == "code"
    ]
    # Read the actual notebook entrypoint. In particular V34 deploys ResidualPolicy.
    match = re.fullmatch(
        r"smart_buildings_inference_server\.SmartBuildingsInferenceServer"
        r"\((\w+)\)\.run\(\)",
        ast.unparse(ast.parse(cells[-1])),
    )
    if not match:
        raise ValueError(f"Unrecognized gateway entrypoint in {path}")
    module = ModuleType(f"transfer_notebook_v{version}")
    module.smart_buildings_inference_server = SimpleNamespace(Policy=LocalPolicy)
    sys.modules[module.__name__] = module
    for cell in cells[:-1]:
        source = cell.replace(
            "from kaggle_evaluation import smart_buildings_inference_server",
            "# Supplied by local harness",
        )
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)  # noqa: S102 -- trusted submission notebook
    policy = getattr(module, match[1])
    if not issubclass(policy, LocalPolicy):
        raise TypeError(f"Invalid notebook policy in {path}")
    return policy


def replay(job):
    version, directory, seed = job
    root = default_data_root()
    random.seed(seed)
    np.random.seed(seed)
    with simulator_working_directory(root):
        from smart_buildings.evaluate import (
            create_building_meta_data,
            load_hybrid_environment,
        )

        env = load_hybrid_environment(directory / "config.gin")
        try:
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0  # Match the shipped gateway.
            spec = env.action_spec()
            policy = notebook_policy(version)(
                create_building_meta_data(env, directory), spec
            )
            obs, _ = env.reset()
            configured = int(env._num_timesteps_in_episode)
            if configured != 8640:
                raise ValueError(f"Unexpected episode length {configured}")
            total = 0.0
            for steps in range(1, configured + 2):
                action = validate_action(policy.get_action(obs), spec)
                obs, reward, terminated, truncated, _ = env.step(action)
                if not math.isfinite(reward):
                    raise ValueError(f"Invalid reward on {directory}, step {steps}")
                total += float(reward)
                if terminated or truncated:
                    break
            if not terminated or truncated or steps < configured:
                raise RuntimeError(f"Incomplete episode on {directory}, step {steps}")
            return {
                "version": version,
                "scenario": "/".join(directory.parts[-2:]),
                "seed": seed,
                "steps": steps,
                "loss": abs(total / steps),
            }
        finally:
            env.close()


def summarize(rows, public):
    result = {}
    for panel in ("existing", "new", "combined"):
        by_version = {}
        for row in rows:
            existing = row["scenario"].startswith("building_train_")
            if panel == "combined" or existing == (panel == "existing"):
                by_version.setdefault(row["version"], []).append(row["loss"])
        scores = {v: sum(losses) / len(losses) for v, losses in by_version.items()}
        result[panel] = {}
        for v, score in sorted(scores.items()):
            # Anchor only the intercept. Every subsequent change comes from the simulator.
            estimate = public[33] + score - scores[33]
            result[panel][v] = {
                "raw": score,
                "anchored": estimate,
                "public": public.get(v),
                "anchored_error": estimate - public[v] if v in public else None,
            }
    return result


def score_report(rows, records):
    public = {
        int(v): float(s)
        for v, s in re.findall(
            r"^\| submission-nb - Version (\d+) \| (\d+\.\d+)\s*\|",
            records,
            re.MULTILINE,
        )
    }
    return {
        "panel_sha256": panel_digest(),
        "summary": summarize(rows, public),
        "episodes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument(
        "--work", type=Path, required=True, help="Generated scenario directory"
    )
    parser.add_argument("--versions", type=int, nargs="+", default=[33, 34, 35, 36, 37])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    root = default_data_root()
    sys.path.insert(0, str(root))
    if args.command == "prepare":
        if work.is_relative_to(root):
            parser.error("Use a work directory outside the simulator data")
        with simulator_working_directory(root):
            prepare(work)
        return
    if (
        not args.report
        or 33 not in args.versions
        or len(set(args.versions)) != len(args.versions)
    ):
        parser.error("Supply --report and unique --versions including 33")
    paths = cases(work)
    marker = work / "transfer-panel.sha256"
    if not marker.is_file() or marker.read_text().strip() != panel_digest():
        parser.error("Generated cases are missing or stale. Run prepare first.")
    if any(not (path / "config.gin").is_file() for path in paths):
        parser.error("Incomplete scenario set. Run prepare first.")
    jobs = [(v, path, 42 + i) for v in args.versions for i, path in enumerate(paths)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(replay, jobs))
    records = (G8 / "submissions/submission_records.md").read_text()
    save_json(args.report, score_report(rows, records))


if __name__ == "__main__":
    main()
