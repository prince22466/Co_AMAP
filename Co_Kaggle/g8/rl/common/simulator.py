"""Local Smart Buildings simulator helpers shared by the RL entry points.

Read in run order: find scenario data, load the baseline notebook controller,
then validate each action and split the reward into loss components.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Mapping

import numpy as np


# 1. Scenario data and simulator setup


def default_data_root() -> Path:
    """Find the shipped simulator data relative to the repository."""
    return Path(__file__).resolve().parents[2] / "competition_material" / "Data"


def discover_scenarios(data_root: Path) -> list[str]:
    """Return sorted building/weather IDs for real config files, even on Windows."""
    scenarios_dir = data_root / "smart_buildings" / "training_scenarios"
    return sorted(
        config.parent.relative_to(scenarios_dir).as_posix()
        for config in scenarios_dir.glob("building_*/*/config.gin")
        if config.is_file()
    )



def verify_training_manifest(data_root: Path, scenarios: list[str]) -> None:
    """Reject missing, substituted, or additional shipped training scenarios."""
    import yaml  # Installed in the organizer's pinned simulator environment.

    manifest_path = data_root / "smart_buildings" / "training_set.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    pairs = manifest["scenarios"]
    expected = [
        f"{pair['building']}/{pair['weather']}" for pair in pairs
    ]
    if (len(expected) != 30 or len(set(expected)) != len(expected)
            or sorted(scenarios) != sorted(expected)):
        raise ValueError(
            "Training scenarios do not match the 30 unique "
            "training_set.yaml building/weather pairs"
        )


@contextmanager
def simulator_working_directory(data_root: Path):
    """Resolve Gin asset paths, restoring the caller's directory on exit.

    The working directory is process-wide. Use worker processes, not threads.
    """
    previous = Path.cwd()
    os.chdir(data_root)
    try:
        yield
    finally:
        os.chdir(previous)


# 2. Baseline controller loading


VERSIONS = (7, 23, 25)


class LocalPolicy:
    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any):
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec


def notebook_path(version: int) -> Path:
    if version not in VERSIONS:
        raise ValueError(f"Supported baseline versions: {VERSIONS}, got {version}")
    return (Path(__file__).resolve().parents[2] / "submissions"
            / f"submission-nb - Version {version}.ipynb")


def load_controller(version: int, *, path: Path | None = None) -> type:
    """Execute the controller cell of a trusted notebook with a local Policy base."""
    source_path = path if path is not None else notebook_path(version)
    notebook = json.loads(source_path.read_text(encoding="utf-8"))
    code_cells = ("".join(cell["source"]) for cell in notebook["cells"]
                  if cell["cell_type"] == "code")
    matches = [source for source in code_cells if "class TransferPolicy(" in source]
    if len(matches) != 1:
        raise ValueError(f"Expected one controller code cell in {source_path}")
    source = matches[0]
    kaggle_import = "from kaggle_evaluation import smart_buildings_inference_server"
    if source.count(kaggle_import) != 1:
        raise ValueError("Expected exactly one Kaggle inference-server import")
    source = source.replace(kaggle_import, "# Local Policy base supplied below")
    module = ModuleType(f"g8_original_submission_v{version}")
    module.__dict__["smart_buildings_inference_server"] = SimpleNamespace(
        Policy=LocalPolicy)
    exec(compile(source, str(source_path), "exec", dont_inherit=True), module.__dict__)
    policy_class = getattr(module, "TransferPolicy", None)
    if not isinstance(policy_class, type) or not issubclass(policy_class, LocalPolicy):
        raise TypeError(f"Missing TransferPolicy in {source_path}")
    return policy_class


# 3. Per-step action validation and scoring


def validate_action(action: dict[str, Any], action_spec: Any) -> dict[str, np.ndarray]:
    """Check the gateway action contract without clipping or coercing dtypes."""
    if set(action) != {"continuous_action", "discrete_action"}:
        raise ValueError(f"Unexpected action keys: {sorted(action)}")
    continuous = np.asarray(action["continuous_action"])
    discrete = np.asarray(action["discrete_action"])
    if continuous.dtype != np.float32 or discrete.dtype != np.int32:
        raise TypeError(f"Expected float32/int32, got {continuous.dtype}/{discrete.dtype}")
    if continuous.shape != action_spec["continuous_action"].shape:
        raise ValueError("Invalid continuous action shape")
    if discrete.shape != action_spec["discrete_action"].shape:
        raise ValueError("Invalid discrete action shape")
    if not np.isfinite(continuous).all() or np.any(np.abs(continuous) > 1.0):
        raise ValueError("Continuous commands must be finite and within [-1, 1]")
    if not np.all((discrete == 0) | (discrete == 1)):
        raise ValueError("Discrete commands must be 0 or 1")
    return {"continuous_action": continuous, "discrete_action": discrete}


def weighted_losses(
    normalized_productivity_regret: float,
    normalized_energy_cost: float,
    normalized_carbon_emission: float,
    weights: Mapping[str, float],
) -> dict[str, float]:
    """Return comfort, energy, and carbon terms whose sum is negative reward.

    The simulator supplies productivity regret as a nonpositive reward term.
    Energy cost and carbon emissions are already costs.
    """
    wp = float(weights["productivity_weight"])
    we = float(weights["energy_cost_weight"])
    wc = float(weights["carbon_emission_weight"])
    total = wp + we + wc
    if total <= 0 or not all(map(math.isfinite, (wp, we, wc, total))):
        raise ValueError("Invalid reward weights")
    return {
        "comfort": -wp * float(normalized_productivity_regret) / total,
        "energy": we * float(normalized_energy_cost) / total,
        "carbon": wc * float(normalized_carbon_emission) / total,
    }
