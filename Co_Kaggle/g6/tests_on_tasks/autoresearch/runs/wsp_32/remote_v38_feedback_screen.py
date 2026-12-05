"""Replay the unchanged champion with and without real pre-submit diagnostics."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath

from remote_v31_dispatch_replays import CHAMPION_SHA, ROOT, make_engine, native_calls, valid_repair, verify_adapter


def classify(row, action, arguments):
    if action == "submit_patch":
        return "submit"
    if action in ("read_file", "edit_file") and valid_repair(action, arguments):
        filename = str(PurePosixPath(arguments["filepath"]))
        if filename == row.get("source"):
            return "localized_read" if action == "read_file" else "localized_edit"
    return action or "no_tool"


def summarize(rows, runs):
    targets = []
    by_case = {(row["issue"], row["arm"]): row for row in rows}
    for (issue, arm), row in by_case.items():
        if arm != "recorded":
            continue
        digest = row["prompt_sha"]
        relevant = {}
        for name in ("recorded", "diagnostic", "exit_only"):
            relevant[name] = [run[(issue, name)]["disposition"] for run in runs]
        reproduced = all(x == "submit" for x in relevant["recorded"])
        repair_direction = {"localized_read", "localized_edit"}
        targets.append({"issue": issue, "prompt_sha": digest, "baseline_submission_reproduced": reproduced,
                        "dispositions": relevant,
                        "diagnostic_only_localization": reproduced
                        and all(x in repair_direction for x in relevant["diagnostic"])
                        and all(x not in repair_direction for x in relevant["exit_only"])})
    controls = {}
    for arm in ("control_submit", "control_edit"):
        counts = Counter()
        for (issue, label), row in by_case.items():
            if arm != label:
                continue
            counts["attempted"] += 1
            a, b = (run[(issue, arm)] for run in runs)
            if a["action"] == b["action"] == row["expected_action"]:
                counts["observed_action_reproduced_twice"] += 1
                if a["arguments"] == b["arguments"]:
                    counts["arguments_stable"] += 1
        controls[arm] = dict(counts)
    return {"targets": targets, "controls": controls}


def run_champion_repeats(rows):
    champion = ROOT / "champion/adapters/wsp_r1"
    verify_adapter(champion, CHAMPION_SHA)
    engine, params = make_engine()
    runs = []
    for slot in (1, 2):
        cases = {}
        for row, action, arguments, _ in native_calls(engine, params, rows, f"champion-{slot}", slot, champion):
            cases[(row["issue"], row["arm"])] = {
                "issue": row["issue"], "arm": row["arm"], "action": action,
                "arguments": arguments, "disposition": classify(row, action, arguments),
            }
        runs.append(cases)
        print(f"Completed champion replay {slot} with {len(cases)} inputs", flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", action="store_true", help="Save replayed actions without the V38-specific comparison")
    args = parser.parse_args()
    packed = args.fixtures.read_bytes()
    if hashlib.sha256(packed).hexdigest() != args.sha:
        raise ValueError("Replay fixture hash mismatch")
    rows = json.loads(gzip.decompress(packed))["rows"]
    if len({(row["issue"], row["arm"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate fixture arm")
    runs = run_champion_repeats(rows)
    report = {"adapter_sha256": CHAMPION_SHA, "fixture_sha256": args.sha,
              "recorded_actions": [list(run.values()) for run in runs]}
    if not args.raw:
        report.update(summarize(rows, runs))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.raw:
        print(json.dumps({"targets": report["targets"], "controls": report["controls"]}), flush=True)


if __name__ == "__main__":
    main()
