"""Unified local evaluation runner for p0..pN models across all available scenarios.

Discovers p<N> model directories under rl/ (p0..p7 and future p8, p9, ...) and
all config.gin scenarios under the shipped training_scenarios tree plus any
--extra-scenarios-dir roots (e.g., prepared transfer/custom buildings/weathers).

Usage (from repository root):
    python -m Co_Kaggle.g8.rl.common.evaluate_all
    python -m Co_Kaggle.g8.rl.common.evaluate_all --workers 4
    python -m Co_Kaggle.g8.rl.common.evaluate_all --extra-scenarios-dir /path/to/custom_scenarios
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import importlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

from .evaluation import SPLIT, mean_loss, save_json
from .profiles import ProfileController
from .simulator import (
    default_data_root,
    load_controller,
    simulator_working_directory,
    validate_action,
    weighted_losses,
)

COMMON_DIR = Path(__file__).resolve().parent
RL_DIR = COMMON_DIR.parent
DEFAULT_OUT = COMMON_DIR / "evaluation_records.json"
DEFAULT_TRANSFER_WORK = Path(tempfile.gettempdir()) / "g8_transfer_panel"
EVAL_SEED = 42


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str  # "baseline" | "profile" | "residual"
    description: str
    checkpoint: str | None = None
    interval: int = 12


def _p_number(name: str) -> int:
    match = re.fullmatch(r"p(\d+)", name)
    return int(match.group(1)) if match else -1


def discover_models(rl_dir: Path = RL_DIR) -> list[str]:
    """Return sorted p<N> directory names (p0, p1, ..., p7, p8, ...)."""
    dirs = [
        d.name for d in rl_dir.iterdir()
        if d.is_dir() and re.fullmatch(r"p\d+", d.name)
    ]
    return sorted(dirs, key=_p_number)


def _best_p5_checkpoint() -> Path:
    candidates = [
        RL_DIR / "p5" / "results" / "pilot" / "best.json",
        RL_DIR / "p5" / "results" / "run1" / "best.json",
    ]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        raise FileNotFoundError("No P5 checkpoint found under rl/p5/results/")
    return min(existing, key=lambda p: float(json.loads(p.read_text())["validation_loss"]))


def resolve_model_spec(name: str) -> ModelSpec:
    """Resolve model metadata and checkpoint path for p0..p7 and future p<N>."""
    if name == "p0":
        return ModelSpec("p0", "baseline", "V23 hierarchical MIMO baseline")
    if name == "p1":
        return ModelSpec(
            "p1", "profile", "Hierarchical residual-profile PPO",
            str(RL_DIR / "p1" / "results" / "run1" / "best.pt"),
        )
    if name == "p2":
        return ModelSpec(
            "p2", "profile", "Linear operating-profile evolutionary search",
            str(RL_DIR / "p2" / "results" / "run1" / "best.pt"),
        )
    if name == "p3":
        return ModelSpec(
            "p3", "profile", "Baseline-gated Double DQN profile selector",
            str(RL_DIR / "p3" / "results" / "run1" / "best.pt"),
        )
    if name == "p4":
        return ModelSpec(
            "p4", "residual", "AdaptiveSAT(2, 4, 0.45, 'temperate') rule over V23",
            str(RL_DIR / "p4" / "results" / "run2_ahu" / "best.json"),
        )
    if name == "p5":
        ckpt = _best_p5_checkpoint()
        return ModelSpec(
            "p5", "residual", f"Continuous residual ES actor ({ckpt.parent.name})",
            str(ckpt),
        )
    if name == "p6":
        return ModelSpec(
            "p6", "residual", "Learned comfort response + P5 residual actor",
            str(RL_DIR / "p6" / "run1" / "best.json"),
        )
    if name == "p7":
        return ModelSpec(
            "p7", "residual", "Weather-gated P6 + cold ZoneActor + warm override",
            str(RL_DIR / "p7" / "results" / "best.json"),
        )

    if name == "p8":
        return ModelSpec("p8", "residual", "Load-adaptive AHU and boiler reset over P7",
                         str(RL_DIR / "p8" / "results" / "best.json"))

    if name == "p9":
        return ModelSpec("p9", "residual", "Demand-weighted plant dispatch over P8",
                         str(RL_DIR / "p9" / "results" / "best.json"))

    # Extensible hook for future p10, ...
    pkg = f"{__package__.rsplit('.', 1)[0]}.{name}"
    for submod in ("checkpoint", "model", "evaluate"):
        try:
            mod = importlib.import_module(f"{pkg}.{submod}")
        except ModuleNotFoundError:
            continue
        if hasattr(mod, "load_policy"):
            return ModelSpec(name, "custom", f"Custom {name} policy via {submod}.load_policy")

    # Fallback: check standard checkpoint locations
    for rel in (
        Path("results") / "best.json",
        Path("results") / "run1" / "best.json",
        Path("run1") / "best.json",
        Path("results") / "run1" / "best.pt",
    ):
        cand = RL_DIR / name / rel
        if cand.is_file():
            kind = "profile" if cand.suffix == ".pt" else "residual"
            return ModelSpec(name, kind, f"Auto-discovered {name} ({rel})", str(cand))
    raise ValueError(
        f"Cannot resolve {name}: define load_policy() in rl/{name}/checkpoint.py "
        "or place a checkpoint in results/best.json"
    )


def load_runtime_policy(spec: ModelSpec) -> tuple[str, Any, int]:
    """Instantiate the policy object inside a worker process."""
    if spec.kind == "baseline":
        return ("baseline", None, 1)

    if spec.kind == "profile":
        state = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
        interval = int(state.get("interval", spec.interval))
        if spec.name == "p1":
            from ..p1.model import ActorCritic
            model = ActorCritic()
        elif spec.name == "p2":
            from ..p2.model import SearchPolicy
            model = SearchPolicy()
        elif spec.name == "p3":
            from ..p3.model import QPolicy
            model = QPolicy()
            if "epsilon" in state["model"]:
                state["model"]["epsilon"] = torch.tensor(0.0)
        else:
            raise ValueError(f"Unknown profile model: {spec.name}")
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        return ("profile", model, interval)

    if spec.kind == "residual":
        if spec.name == "p4":
            from ..p4.ahu import AdaptiveSAT
            saved = json.loads(Path(spec.checkpoint).read_text(encoding="utf-8"))
            settings = saved["policy"]["settings"]
            actor = AdaptiveSAT(**settings)
            return ("residual", actor, 1)
        if spec.name == "p5":
            from ..p5.train import load_actor
            actor, _, _ = load_actor(Path(spec.checkpoint))
            return ("residual", actor, 1)
        if spec.name == "p6":
            from ..p6.checkpoint import load_checkpoint
            _, actor, _ = load_checkpoint(Path(spec.checkpoint))
            return ("residual", actor, 1)
        if spec.name == "p7":
            from ..p5.train import read_json
            from ..p7.checkpoint import load_p7
            actor = load_p7(read_json(Path(spec.checkpoint)))
            return ("residual", actor, 1)

        if spec.name == "p8":
            from ..p8.checkpoint import load_candidate
            return ("residual", load_candidate(Path(spec.checkpoint)), 1)

        if spec.name == "p9":
            from ..p9.checkpoint import load_candidate
            return ("residual", load_candidate(Path(spec.checkpoint)), 1)

    if spec.kind == "custom":
        pkg = f"{__package__.rsplit('.', 1)[0]}.{spec.name}"
        for submod in ("checkpoint", "model", "evaluate"):
            try:
                mod = importlib.import_module(f"{pkg}.{submod}")
            except ModuleNotFoundError:
                continue
            if hasattr(mod, "load_policy"):
                loaded = mod.load_policy()
                if isinstance(loaded, tuple) and len(loaded) == 2:
                    return ("profile", loaded[0], int(loaded[1]))
                return ("residual", loaded, 1)

    raise ValueError(f"Unsupported model spec: {spec}")


def ensure_transfer_scenarios(data_root: Path, work: Path = DEFAULT_TRANSFER_WORK) -> Path:
    """Prepare the 12 generated building_0500/0501 scenarios if missing or stale."""
    from .transfer.benchmark import panel_digest, prepare

    marker = work / "transfer-panel.sha256"
    expected = panel_digest()
    already_prepared = marker.is_file() and marker.read_text(encoding="utf-8").strip() == expected
    if not already_prepared:
        root = data_root.resolve()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        with simulator_working_directory(root):
            prepare(work)
    # Gin's ast.literal_eval fails on Windows backslashes like "\Users" in config.gin.
    for cfg in work.glob("*/*/config.gin"):
        text = cfg.read_text(encoding="utf-8")
        if "\\" in text:
            cfg.write_text(text.replace("\\", "/"), encoding="utf-8")
    return work


def discover_all_scenarios(
    data_root: Path,
    extra_dirs: list[Path],
    split: str,
    *,
    include_transfer: bool = True,
    transfer_work: Path = DEFAULT_TRANSFER_WORK,
) -> list[dict[str, str]]:
    """Discover shipped + generated transfer + extra scenarios (supports new buildings/weathers)."""
    shipped_root = data_root / "smart_buildings" / "training_scenarios"
    shipped_configs = sorted(shipped_root.glob("building_*/*/config.gin"))
    shipped_names = [c.parent.relative_to(shipped_root).as_posix() for c in shipped_configs]

    selected_shipped: list[tuple[str, Path]] = []
    if split == "all":
        selected_shipped = [(n, shipped_root / n / "config.gin") for n in shipped_names]
    else:
        wanted_buildings: set[str] = set()
        if split in ("validation", "validation_test"):
            wanted_buildings.update(f"building_train_{i}" for i in SPLIT["validation"])
        if split in ("test", "validation_test"):
            wanted_buildings.update(f"building_train_{i}" for i in SPLIT["test"])
        if split == "train":
            wanted_buildings.update(f"building_train_{i}" for i in SPLIT["train"])
        for name in shipped_names:
            if name.split("/")[0] in wanted_buildings:
                selected_shipped.append((name, shipped_root / name / "config.gin"))

    entries: list[dict[str, str]] = [
        {"scenario": name, "source": "shipped", "config_path": str(path)}
        for name, path in selected_shipped
    ]
    seen = {e["scenario"] for e in entries}

    if include_transfer:
        t_dir = ensure_transfer_scenarios(data_root, transfer_work).resolve()
        for cfg in sorted(t_dir.glob("*/*/config.gin")):
            name = cfg.parent.relative_to(t_dir).as_posix()
            if name not in seen:
                entries.append({"scenario": name, "source": "transfer", "config_path": str(cfg)})
                seen.add(name)

    for extra in extra_dirs:
        extra = extra.resolve()
        for cfg in sorted(extra.glob("*/*/config.gin")):
            name = cfg.parent.relative_to(extra).as_posix()
            if name not in seen:
                entries.append({"scenario": name, "source": str(extra), "config_path": str(cfg)})
                seen.add(name)
    return entries


def _run_episode(task: tuple[str, dict[str, str], ModelSpec, int | None, int]) -> dict[str, Any]:
    root_text, scenario_entry, spec, steps, seed = task
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cache = Path(tempfile.gettempdir()) / "g8_rl_eval_all_cache" / str(os.getpid())
    for key, name in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "mpl"), ("XDG_CACHE_HOME", "xdg")):
        d = cache / name
        d.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, str(d))

    root = Path(root_text).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    kind, runtime_obj, interval = load_runtime_policy(spec)
    config_path = Path(scenario_entry["config_path"])

    with simulator_working_directory(root):
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

        env = load_hybrid_environment(config_path)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0  # Match shipped gateway.
        try:
            spec_actions = env.action_spec()
            metadata = create_building_meta_data(env, config_path.parent)
            baseline = load_controller(23)(metadata, spec_actions)
            controller = ProfileController(baseline) if kind == "profile" else None
            obs, _ = env.reset()
            configured = int(env._num_timesteps_in_episode)
            limit = steps if steps is not None else configured + 2

            count = 0
            raw_sum = 0.0
            parts_sum = {"comfort": 0.0, "energy": 0.0, "carbon": 0.0}
            done = terminated = truncated = False

            while count < limit and not done:
                if kind == "baseline":
                    command = baseline.get_action(obs)
                elif kind == "profile":
                    if count % interval == 0:
                        x = controller.features(obs)
                        with torch.no_grad():
                            logits, _ = runtime_obj(torch.from_numpy(x))
                        controller.select(int(logits.argmax().item()))
                    command = controller.get_action(obs)
                elif kind == "residual":
                    nominal = baseline.get_action(obs)
                    command = runtime_obj.apply(baseline, obs, nominal)
                else:
                    raise ValueError(f"Unknown runtime kind: {kind}")

                command = validate_action(command, spec_actions)
                obs, reward, terminated, truncated, _ = env.step(command)
                reward = float(reward)
                if not math.isfinite(reward):
                    raise ValueError(f"Nonfinite reward at {scenario_entry['scenario']}/{count}")
                raw_sum += reward

                _, response = env.get_reward_info_and_response()
                parts = weighted_losses(
                    response.normalized_productivity_regret,
                    response.normalized_energy_cost,
                    response.normalized_carbon_emission,
                    env.reward_function.weights,
                )
                for k in parts_sum:
                    parts_sum[k] += parts[k]

                count += 1
                done = bool(terminated or truncated)

            return {
                "scenario": scenario_entry["scenario"],
                "source": scenario_entry["source"],
                "steps": count,
                "full_episode": bool(terminated and count >= configured),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "mean_loss": 0.0 if raw_sum == 0.0 else -raw_sum / count,
                "loss_components": {k: v / count for k, v in parts_sum.items()},
            }
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()


def _summarize_model(rows: list[dict[str, Any]], baseline_loss: float | None) -> dict[str, Any]:
    loss = mean_loss(rows)
    comps = {
        k: float(np.mean([r["loss_components"][k] for r in rows]))
        for k in ("comfort", "energy", "carbon")
    }
    summary: dict[str, Any] = {
        "mean_loss": loss,
        "loss_components": comps,
        "num_scenarios": len(rows),
    }
    if baseline_loss is not None and baseline_loss > 0:
        summary["delta_vs_p0"] = loss - baseline_loss
        summary["reduction_vs_p0_pct"] = 100.0 * (1.0 - loss / baseline_loss)
    return summary


def _print_summary(records: dict[str, Any]) -> None:
    print("\n=== Final Scores (lower is better) ===")
    header = f"{'Model':<6} {'Mean Loss':>11} {'Comfort':>10} {'Energy':>10} {'Carbon':>10} {'vs P0':>9}  Description"
    print(header)
    print("-" * len(header))
    for name, entry in records["models"].items():
        s = entry["summary"]
        c = s["loss_components"]
        vs_p0 = f"{s['reduction_vs_p0_pct']:+7.2f}%" if "reduction_vs_p0_pct" in s else "      —"
        print(
            f"{name:<6} {s['mean_loss']:>11.6f} {c['comfort']:>10.6f} "
            f"{c['energy']:>10.6f} {c['carbon']:>10.6f} {vs_p0:>9}  {entry['description']}"
        )

    print("\n=== Per-Scenario Breakdown ===")
    model_names = list(records["models"].keys())
    scenarios = [r["scenario"] for r in records["models"][model_names[0]]["scenarios"]]
    col_w = 10
    row_hdr = f"{'Scenario':<34} " + " ".join(f"{m:>{col_w}}" for m in model_names)
    print(row_hdr)
    print("-" * len(row_hdr))
    for i, sc in enumerate(scenarios):
        vals = " ".join(
            f"{records['models'][m]['scenarios'][i]['mean_loss']:>{col_w}.6f}"
            for m in model_names
        )
        print(f"{sc:<34} {vals}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="*", default=None,
        help="Model names to evaluate (default: all discovered p0..pN in rl/)",
    )
    parser.add_argument(
        "--split", choices=("validation", "test", "validation_test", "train", "all"),
        default="all",
        help="Shipped scenario split (default: all = all 30 shipped scenarios)",
    )
    parser.add_argument(
        "--no-transfer", action="store_true",
        help="Exclude the 12 generated building_0500/0501 scenarios from rl/common/transfer",
    )
    parser.add_argument(
        "--transfer-work", type=Path, default=DEFAULT_TRANSFER_WORK,
        help="Directory for prepared rl/common/transfer scenarios",
    )
    parser.add_argument(
        "--extra-scenarios-dir", type=Path, action="append", default=[],
        help="Additional scenario root(s) containing <building>/<weather>/config.gin",
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Optional step cap (default: None = full 8640-step episode)",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    data_root = default_data_root()
    scenarios = discover_all_scenarios(
        data_root,
        args.extra_scenarios_dir,
        args.split,
        include_transfer=not args.no_transfer,
        transfer_work=args.transfer_work,
    )
    if not scenarios:
        raise SystemExit("No scenarios discovered.")

    model_names = args.models if args.models else discover_models()
    specs = [resolve_model_spec(name) for name in model_names]

    records: dict[str, Any] = {
        "split": args.split,
        "steps": args.steps if args.steps is not None else "full",
        "seed": args.seed,
        "num_scenarios": len(scenarios),
        "scenarios": [
            {"scenario": s["scenario"], "source": s["source"]} for s in scenarios
        ],
        "models": {},
    }

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if (
            existing.get("split") == records["split"]
            and existing.get("steps") == records["steps"]
            and existing.get("seed") == records["seed"]
            and existing.get("scenarios") == records["scenarios"]
        ):
            records["models"] = existing.get("models", {})
    p0_loss: float | None = (
        records["models"]["p0"]["summary"]["mean_loss"]
        if "p0" in records["models"]
        else None
    )

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        for spec in specs:
            t0 = time.perf_counter()
            tasks = [
                (str(data_root), sc, spec, args.steps, args.seed + i)
                for i, sc in enumerate(scenarios)
            ]
            rows = []
            for row in pool.map(_run_episode, tasks):
                rows.append(row)
                print(
                    f"  [{spec.name}] {row['scenario']}: loss={row['mean_loss']:.6f} "
                    f"({len(rows)}/{len(scenarios)})",
                    flush=True,
                )
            elapsed = time.perf_counter() - t0
            summary = _summarize_model(rows, p0_loss)
            if spec.name == "p0":
                p0_loss = summary["mean_loss"]
                summary["delta_vs_p0"] = 0.0
                summary["reduction_vs_p0_pct"] = 0.0
            summary["wall_seconds"] = round(elapsed, 2)

            records["models"][spec.name] = {
                "kind": spec.kind,
                "description": spec.description,
                "checkpoint": spec.checkpoint,
                "summary": summary,
                "scenarios": rows,
            }
            records["models"] = dict(
                sorted(records["models"].items(), key=lambda kv: _p_number(kv[0]))
            )
            save_json(out_path, records)
            print(
                f"[{spec.name}] mean_loss={summary['mean_loss']:.6f} "
                f"({elapsed:.1f}s) -> saved {out_path.name}",
                flush=True,
            )

    _print_summary(records)
    print(f"\nSaved full records to: {out_path}")


if __name__ == "__main__":
    main()
