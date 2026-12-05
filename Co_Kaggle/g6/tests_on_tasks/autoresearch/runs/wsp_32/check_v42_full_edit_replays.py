"""Apply the evaluator's edit matcher and the fixed V37 regression probes to V42 outputs."""

import argparse
import gzip
import json
from pathlib import Path

from audit_replay_failure_evidence import ToolResponseDecoder
from build_v38_feedback_replays import HERE, digest, load_inputs, observed_diff, read_pinned
from build_v39_reread_replays import V38, WHEEL_SHA, load_matcher
from check_v39_reread_edits import evaluate_edit, matched_visible_source
from remote_v31_dispatch_replays import CHAMPION_SHA


ARMS = {"champion", "source", "matched"}
V39 = HERE / "evals/v39_reread"


def check(args):
    filename = "partial.json" if args.partial else "native_summary.json"
    source = (args.run_dir / filename).read_bytes()
    summary = json.loads(source)
    if summary["adapter_sha256"] != CHAMPION_SHA or not summary["zero_bias_control_match"]:
        raise ValueError("Expected complete champion-backed V42 generation")
    fixture = json.loads(gzip.decompress(read_pinned(args.run_dir / "fixtures.json.gz", summary["fixture_sha256"])))
    rows = {r["issue"]: r for r in fixture["rows"]}
    observed = {(r["issue"], r["arm"]) for r in summary["results"]}
    expected = {(issue, arm) for issue in rows for arm in ARMS}
    if (not observed or observed - expected or len(summary["results"]) != len(observed)
            or (not args.partial and observed != expected)):
        raise ValueError("Replay outcomes do not match the complete fixture")
    v39 = json.loads(gzip.decompress(read_pinned(V39 / "fixtures.json.gz", fixture["v39_fixture_sha256"])))
    v38 = json.loads(gzip.decompress(read_pinned(V38 / "fixtures.json.gz", v39["prior_fixture_sha256"])))
    audit = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", v38["audit_sha256"]))
    originals, _, _ = load_inputs(audit, args.task_index)
    tasks = {r["instance_id"]: r for r in map(json.loads, args.task_index.read_bytes().splitlines())}
    cases = {c["issue"]: c for c in audit["cases"]}
    checks = {p["issue"]: p for p in v38["checks"]}
    decoder = ToolResponseDecoder(args.tokenizer)
    matcher = load_matcher(args.edit_wheel)
    cache = {}
    reports = []
    for action in summary["results"]:
        issue, arm = action["issue"], action["arm"]
        row = rows[issue]
        detail = {"issue": issue, "arm": arm, "cohort": row["cohort"], "action": action["action"],
                  "complete_tool_call": action["complete_tool_call"], "status": "no_complete_edit",
                  "generated_token_count": len(action["generated_tokens"])}
        if action["action"] == "edit_file" and action["complete_tool_call"]:
            matched = matched_visible_source(action, row, decoder, matcher)
            detail.update(matched_in_visible_source=matched,
                          status="matched_returned_source" if matched else "unmatched_returned_source")
            if args.run_checks and issue in cases and matched:
                case = cases[issue]
                key = issue, json.dumps(action["arguments"], sort_keys=True)
                if key not in cache:
                    old = observed_diff(originals[case["replay_prompt_sha256"]], decoder, case)
                    cache[key] = evaluate_edit(action, case, checks[issue], old, tasks[issue], args.snapshots, matcher)
                detail.update(cache[key])
        reports.append(detail)
    return {"native_summary_sha256": digest(source), "matcher_sha256": WHEEL_SHA,
            "complete_grid": observed == expected, "enabled_regression_checks": args.run_checks, "edits": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run-dir", "task-index", "tokenizer", "edit-wheel", "snapshots"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--partial", action="store_true", help="Check the saved progress file if the run timed out")
    parser.add_argument("--run-checks", action="store_true", help="Rerun fixed commands after reviewing generated edits")
    args = parser.parse_args()
    report = check(args)
    (args.run_dir / "repair_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{key: row[key] for key in ("issue", "arm", "action", "status")} for row in report["edits"]]))


if __name__ == "__main__":
    main()
