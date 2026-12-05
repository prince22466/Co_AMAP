"""Fit one champion-based weight edit for checking source before submission."""

import argparse
import gzip
import io
import json
import zipfile
from pathlib import Path

import torch

from build_v38_feedback_replays import read_pinned
from remote_v31_measured_repair import CALL, CHAMPION_SHA, LAYER, load_replay
from remote_v44_repair_adapter import SPARSITY, compile_arms
from remote_v48_edit_adapter import dry_probe, protection_row, read_factor, screen, write_factor
from remote_v51_compound_adapter import CONTROLS_SHA


FITTING_SHA = "8264be8aa254aa714542c5de983ca0d3397c02b5823c576267cbf55429355337"
NATIVE_SHA = "4c27cfc9c15c098875301e8655f7278b1d000eb9f0cd29fb62c9452678dddafb"
FITTING_ISSUES = {"fastapi_14479", "rich_3061"}
NATIVE_ISSUES = {"fastapi_14794", "requests_6589"}


def target_rows(fitting, fixture, boundary, tools):
    options = [tools["run_command"], tools["submit_patch"]]
    fit_rows = fitting["fitting"]
    native = [row for row in fixture["cases"] if "submission_grader" in row]
    if ({row["issue"] for row in fit_rows} != FITTING_ISSUES or len(fit_rows) != len(FITTING_ISSUES)
            or {row["issue"] for row in native} != NATIVE_ISSUES or len(native) != len(NATIVE_ISSUES)
            or set(fitting["native_holdout"]) != NATIVE_ISSUES):
        raise ValueError("Expected two disjoint fitting and two native development snapshots")
    for row in fit_rows:
        if [row[name][:len(boundary) + 1] for name in ("check", "submit")] != [
            boundary + [token] for token in options
        ]:
            raise ValueError("The compiled actions differ at the expected shared tool decision")
    return tuple([
        {"issue": row["issue"], "ids": row["tokens"] + boundary, "options": options,
         "expected": 0, "kind": label}
        for row in rows
    ] for rows, label in ((fit_rows, "fitting"), (native, "native_holdout")))


def promotion(rows):
    native = [row for row in rows if row["kind"] == "native_holdout"]
    advantages = {row["issue"]: row["candidate"]["expected_margin"] - max(
        row["champion"]["expected_margin"], row["random"]["expected_margin"]
    ) for row in native}
    changed = [row["issue"] for row in rows if row["kind"] == "protected_action"
               and row["candidate"]["winning_token"] != row["champion"]["winning_token"]]
    passed = (len(native) == len(NATIVE_ISSUES) and min(advantages.values()) >= 0.125 and not changed
              and any(row["candidate"]["expected_margin"] > 0 for row in native))
    return {"continue_to_native_replay": passed, "heldout_advantage_over_both_controls": advantages,
            "protected_action_changes": changed}


def protection_rows(protections, boundary, tools):
    used = FITTING_ISSUES | NATIVE_ISSUES
    calibration = [protection_row(row, boundary, tools) for row in protections["fitting_protection"]
                   if row["issue"] not in used and row.get("after_fixed_pytest_exit") == 0]
    validation = [protection_row(row, boundary, tools) for row in protections["validation_protection"]]
    if (len(calibration), len(validation)) != (1, 6) or any(row["issue"] in used for row in validation):
        raise ValueError("Expected one passing calibration and six disjoint validation protections")
    return calibration, validation


@torch.inference_mode()
def run(fitting, fixture, protections, output):
    tokenizer, tools, champion, original, replay = load_replay()
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    model, layer = replay.model, replay.layer.mlp.down_proj
    fit, holdout = target_rows(fitting, fixture, boundary, tools)
    calibration, validation = protection_rows(protections, boundary, tools)
    print("Capturing post-edit histories from the unchanged champion.", flush=True)
    fitting_states = [dry_probe(model, layer, row) for row in fit]
    protected_states = [dry_probe(model, layer, row) for row in calibration]
    read, read_info = read_factor(fitting_states, protected_states)
    write, write_info = write_factor(model, layer, fitting_states, protected_states, read)
    shas, arms = compile_arms(champion, output, read, write, original, layer=LAYER)
    measurements = screen(model, layer, fit + holdout + calibration + validation, arms)
    return {"fitting_sha256": FITTING_SHA, "native_fixture_sha256": NATIVE_SHA,
            "preservation_sha256": CONTROLS_SHA, "adapter_sha256": {"champion": CHAMPION_SHA, **shas},
            "layer": LAYER, "sparse_coordinates": SPARSITY, "read_fit": read_info, "write_fit": write_info,
            "measurements": measurements, "promotion": promotion(measurements)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("fitting", "native", "preservation", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    fitting = json.loads(gzip.decompress(read_pinned(args.fitting, FITTING_SHA)))
    with zipfile.ZipFile(io.BytesIO(read_pinned(args.native, NATIVE_SHA))) as archive:
        fixture = json.loads(archive.read("rollouts.json"))
    protections = json.loads(gzip.decompress(read_pinned(args.preservation, CONTROLS_SHA)))
    args.output.mkdir(parents=True, exist_ok=True)
    report = run(fitting, fixture, protections, args.output)
    (args.output / "fitting_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["promotion"]), flush=True)


if __name__ == "__main__":
    main()
