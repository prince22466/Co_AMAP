"""Reproduce the optimistic comfort-only score ceiling on the archived cold pair."""
import argparse
import json
from pathlib import Path


def ceiling(reference, candidate, improvement=0.15):
    """Grant zero discomfort, freezing the candidate's energy and carbon."""
    target = reference["loss"] * (1.0 - improvement)
    energy_carbon = candidate["energy"] + candidate["carbon"]
    return {
        "target_loss": target,
        "zero_discomfort_loss_at_fixed_energy_carbon": energy_carbon,
        "optimistic_reduction_vs_p20": 1.0 - energy_carbon / reference["loss"],
        "additional_energy_carbon_cut_after_zero_discomfort": max(
            0.0, 1.0 - target / energy_carbon
        ) if energy_carbon else 0.0,
    }


def archived_cold_pair(receipt):
    result = {
        "scope": (
            "Archived 720-step local development cases, not the held-out gate. "
            "Remove all discomfort while keeping P23 energy and carbon fixed. "
            "This is score arithmetic, not an achievable controller, or a "
            "bound on a controller that also changes energy or carbon."
        ),
        "equal_building_mean": ceiling(receipt["scores"]["p20"], receipt["scores"]["p23"]),
    }
    for case_name, case in receipt["cases"].items():
        rows = case["rows"]
        p20 = {"loss": rows["p20"]["mean_loss"], **rows["p20"]["loss_components"]}
        result[case_name] = ceiling(p20, rows["p23"]["loss_components"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "receipt", type=Path, nargs="?",
        default=Path(__file__).resolve().parents[2] / "results" / "paired_room_demand_development_720.json",
    )
    args = parser.parse_args()
    print(json.dumps(archived_cold_pair(json.loads(args.receipt.read_text())), indent=2))
