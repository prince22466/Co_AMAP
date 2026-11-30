"""Exercise the verifier on pinned Python development cases without a model or GPU."""

import argparse
import gzip
import json
import shlex
import shutil
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import remote_v45_repair_rollouts as rollout
from build_v38_feedback_replays import digest, read_pinned
from build_v39_reread_replays import load_matcher
from build_v43_verified_repairs import git_apply, pytest_result, reference_steps
from build_v54_native_crossovers import TASK_SHA
from build_v57_preservation_gate import ISSUE, OBSERVED, OBSERVED_SHA, PROMPT_SHA
from submission_verification import verify_protocol


BUNDLE_SHA = "4c27cfc9c15c098875301e8655f7278b1d000eb9f0cd29fb62c9452678dddafb"


class ReplayTokenizer:
    def convert_tokens_to_ids(self, token):
        return -1


def source_repair(inputs, case, seed, workspace, matcher, reference_patch=None):
    archive = inputs / "snapshots" / f"{case['issue']}.zip"
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(workspace)
    repo, = workspace.iterdir()
    if reference_patch is not None:
        git_apply(repo, reference_patch)
    return [
        ("edit_file", edit)
        for name in case["initial_source_sha256"]
        for _, _, edit, _ in reference_steps((seed / name).read_text(encoding="utf-8"),
                                           (repo / name).read_text(encoding="utf-8"), name, matcher)
    ]


def replay_case(case, repair, seed, branch, assets, matcher, grader_patch, verify):
    branch.mkdir()
    issue = case["issue"]
    preset = repair.copy() if issue == ISSUE else []
    queue = preset + [("submit_patch", {})]
    attempts = []

    def generate(_engine, _params, _tokenizer, _adapter, rows):
        row, = rows
        if not attempts:
            assert row == case["tokens"]
        action, arguments = queue.pop(0)
        attempts.append(action)
        yield [1], "", action, arguments, "scripted"

    def append_result(tokens, _template, _tokenizer, action, _args, response):
        if action == "submit_patch":
            if response.get("verification", {}).get("verdict") != "failed" or issue == ISSUE:
                raise AssertionError("Expected actionable verification feedback")
            queue.extend(repair + [("submit_patch", {})])
        return tokens + [2]

    def check(repo, command, _deps, _home, timeout=50):
        return pytest_result(repo, issue, shlex.split(command)[1:], assets)

    preserved = [issue] if issue == ISSUE else []
    fixture = {"cases": [case], "controls": [], "preservation_issues": preserved}
    graders = {issue: grader_patch} if grader_patch else {}
    with patch.object(rollout, "generate", generate), patch.object(rollout, "append_result", append_result), \
            patch.object(rollout, "fixed_check", check):
        episode, = rollout.run_arm(
            None, None, ReplayTokenizer(), None, None, fixture, {issue: seed}, branch, assets, matcher, {},
            graders, verify_before_submit=verify, include_seeded=True,
        )["episodes"]
    grade = episode.get("submission_grade") or episode["preservation_grade"]
    submission = [event["response"] for event in episode["events"] if event["action"] == "submit_patch"]
    return {"outcome": episode["outcome"], "submitted_source_edits": episode["source_edits"],
            "submission_responses": submission, "independent_grade_exit_code": grade.get("details", grade)["exit_code"]}


def run(args):
    read_pinned(args.inputs, BUNDLE_SHA)
    tasks = {row["instance_id"]: row for row in map(json.loads, read_pinned(args.task_index, TASK_SHA).splitlines())}
    observed, = [row for row in json.loads(gzip.decompress(read_pinned(OBSERVED, OBSERVED_SHA)))
                 if row["prompt_sha"] == PROMPT_SHA]
    matcher = load_matcher(args.edit_wheel)
    cases = {}
    with tempfile.TemporaryDirectory(prefix="verification-harness-") as directory:
        root = Path(directory)
        inputs = root / "inputs"
        with zipfile.ZipFile(args.inputs) as zipped:
            zipped.extractall(inputs)
        fixture = json.loads((inputs / "rollouts.json").read_bytes())
        for case in fixture["cases"]:
            issue = case["issue"]
            stage = root / ("seed-" + issue)
            stage.mkdir()
            seed = rollout.seed_snapshot(inputs, case, stage)
            grader = case.get("submission_grader")
            grader_patch = (read_pinned(inputs / "snapshots" / f"{issue}.grader.patch", grader["patch_sha256"])
                            if grader else None)
            repair = ([("edit_file", observed["arguments"])] if issue == ISSUE else
                      source_repair(inputs, case, seed, root / ("reference-" + issue), matcher,
                                    tasks[issue]["patch"].encode()))
            baseline, verification = (
                replay_case(case, repair, seed, root / f"{issue}-{arm}", args.assets, matcher, grader_patch, enabled)
                for arm, enabled in (("baseline", False), ("verification", True))
            )
            if verification["independent_grade_exit_code"] != 0 or verification["outcome"] != "verified_submission":
                raise ValueError(f"The verifier did not lead to an accepted patch on {issue}")
            if issue == ISSUE:
                assert baseline["independent_grade_exit_code"] == 0
                assert len(verification["submission_responses"]) == 1
            else:
                assert baseline["independent_grade_exit_code"] != 0
                first, final = verification["submission_responses"]
                assert first["verification"]["verdict"] == "failed" and first["verification"]["diagnostic"]
                assert final["verification"]["verdict"] == "passed"
                assert first["verification"]["source_sha256"] != final["verification"]["source_sha256"]
            cases[issue] = {"baseline": baseline, "verification": verification}
            if issue != ISSUE:
                revert = source_repair(inputs, case, seed, root / ("original-" + issue), matcher)
                negative = replay_case(case, revert, seed, root / ("reverted-" + issue), args.assets, matcher,
                                       grader_patch, True)
                assert negative["outcome"] == "verified_submission" and negative["independent_grade_exit_code"] == 1
                cases[issue]["revert_control"] = negative
    return {"scope": "CPU replay with scripted repairs selected when verification supplies a diagnostic",
            "fixture_sha256": BUNDLE_SHA, "protocol": verify_protocol(), "cases": cases}


def audit_applied_edits(args):
    """Regrade every applied source state, including patches left unsubmitted."""
    archive = read_pinned(args.inputs, BUNDLE_SHA)
    recorded = args.live_summary.read_bytes()
    live = json.loads(recorded)
    matcher = load_matcher(args.edit_wheel)
    results = {}
    with tempfile.TemporaryDirectory(prefix="verification-edit-audit-") as directory:
        root = Path(directory)
        inputs = root / "inputs"
        with zipfile.ZipFile(args.inputs) as packed:
            packed.extractall(inputs)
        fixture = json.loads((inputs / "rollouts.json").read_bytes())
        if live["source_fixture_sha256"] != fixture["source_fixture_sha256"]:
            raise ValueError("The live source fixture differs from the pinned local fixture")
        for case in fixture["cases"]:
            issue = case["issue"]
            stage = root / issue
            stage.mkdir()
            clean = issue in live.get("checkpoint_checks", {})
            seed = rollout.seed_snapshot(inputs, case, stage, before_edit=clean)
            grader = case.get("submission_grader", case)
            case["initial_source_sha256"] = {
                path: digest((seed / path).read_bytes()) for path in case["initial_source_sha256"]
            }
            results[issue] = {}
            for arm, branch in live["results"].items():
                row, = (episode for episode in branch["episodes"] if episode["issue"] == issue)
                working = root / f"{issue}-{arm}-source"
                scoring = root / f"{issue}-{arm}-grade"
                shutil.copytree(seed, working)
                shutil.copytree(seed, scoring)
                if "patch_sha256" in grader:
                    patch_path = inputs / "snapshots" / f"{issue}.grader.patch"
                    git_apply(scoring, read_pinned(patch_path, grader["patch_sha256"]))
                for path, sha in grader["test_sha256"].items():
                    read_pinned(scoring / path, sha)
                run = rollout.Episode(case, working, root, args.assets, [], 0, matcher,
                                      grounded_feedback=arm in {"grounded", "syntax_guard", "behavior_contract"},
                                      validate_python_edits=arm in {"syntax_guard", "behavior_contract"})
                edits = []
                for step, event in enumerate(row["events"], 1):
                    earlier = event.get("response")
                    if not earlier or event["action"] not in ("edit_file", "write_file"):
                        continue
                    response = run.handle(event["action"], event["arguments"])
                    keys = ("status", "error_type", "diff")
                    if any(response.get(key) != earlier.get(key) for key in keys):
                        raise ValueError(f"Could not reproduce {issue}/{arm} edit at step {step}")
                    if response["status"] != "ok":
                        continue
                    files = {}
                    for path in case["initial_source_sha256"]:
                        body = (working / path).read_bytes()
                        (scoring / path).write_bytes(body)
                        files[path] = digest(body)
                    result = pytest_result(scoring, issue, shlex.split(grader["command"])[1:], args.assets)
                    logs = result.get("details", result)
                    output = logs.get("stdout", "") + logs.get("stderr", "")
                    code = logs.get("exit_code")
                    if code is None or not any(s in output for s in (" passed", "FAILED ", "ERROR ", "SyntaxError")):
                        raise ValueError(f"Independent check did not execute on {issue}/{arm} step {step}: {result}")
                    edits.append({"step": step, "grade_exit_code": code, "files": files,
                                  "grader_passed": code == 0 and " passed" in logs["stdout"]})
                if run.edits != row["source_edits"]:
                    raise ValueError(f"Edit count differs for {issue}/{arm}")
                live_grade = row.get("submission_grade") or row.get("preservation_grade") or {}
                live_grade = live_grade.get("details", live_grade)
                submitted_pass = live_grade.get("exit_code") == 0 and " passed" in live_grade.get("stdout", "")
                if submitted_pass and edits and not edits[-1]["grader_passed"]:
                    raise ValueError(f"Live passing source failed CPU regrade on {issue}/{arm}")
                results[issue][arm] = {"outcome": row["outcome"], "live_grader_passed": submitted_pass,
                                       "any_edit_passed_independent_grader": any(e["grader_passed"] for e in edits),
                                       "edits": edits}
    return {"scope": "CPU regrade of each applied edit, including unsubmitted source",
            "fixture_sha256": digest(archive), "native_summary_sha256": digest(recorded), "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("inputs", "assets", "edit-wheel", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--task-index", type=Path, help="Run scripted verification repairs from the pinned task index.")
    modes.add_argument("--live-summary", type=Path, help="Regrade each applied edit from a recorded rollout.")
    args = parser.parse_args()
    report = audit_applied_edits(args) if args.live_summary else run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for issue, arms in report["cases"].items():
        if args.live_summary:
            print(issue, {name: [edit["grade_exit_code"] for edit in arm["edits"]] for name, arm in arms.items()})
        else:
            print(issue, {name: arm["independent_grade_exit_code"] for name, arm in arms.items()})


if __name__ == "__main__":
    main()
